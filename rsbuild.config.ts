import { defineConfig, type RequestHandler } from '@rsbuild/core';
import { pluginTypeCheck } from '@rsbuild/plugin-type-check';
import { execSync } from 'node:child_process';
import { readdir } from 'node:fs';
import { stat } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import type { ServerResponse } from 'node:http';
import parseUrl from 'parseurl';
import send from 'send';

let gitCommit = '(unknown)';
try {
  gitCommit = execSync('git rev-parse --short HEAD').toString().trim();
} catch (e) {
  console.warn('Failed to fetch Git commit hash', e);
}

export default defineConfig({
  source: {
    entry: {
      index: './src/main.ts',
      embed: './src/main.ts',
    },
    // Legacy decorators are used with `reflect-metadata`.
    // TODO: Migrate to TypeScript 5.0 / TC39 decorators.
    decorators: {
      version: 'legacy',
    },
    define: {
      __COMMIT_HASH: JSON.stringify(gitCommit),
    },
  },
  html: {
    template: './src/index.html',
  },
  output: {
    target: 'web',
    // Mark Node.js built-in modules as external.
    externals: ['fs', 'path', 'url'],
    // TODO: These should be converted to use `new URL('./file.wasm', import.meta.url)`
    // so that the bundler can resolve them. In the meantime, they're expected to be
    // at the root.
    copy: [
      { from: 'src/**/*.wasm', to: '[name][ext]' },
      { from: 'node_modules/librw/lib/librw.wasm', to: 'static/js/[name][ext]' },
      { from: 'src/vendor/basis_universal/basis_transcoder.wasm', to: 'static/js/[name][ext]' },
    ],
  },
  // Enable async TypeScript type checking.
  plugins: [pluginTypeCheck()],
  tools: {
    rspack(config) {
      config.node = { ...config.node, __dirname: false };
    },
    // Disable standards-compliant class field transforms.
    swc: {
      jsc: {
        transform: {
          useDefineForClassFields: false,
        },
      },
    },
  },
  // Disable fallback to index for 404 responses.
  server: {
    htmlFallback: false,
  },
  // Setup middleware to serve the `data` directory.
  dev: {
    setupMiddlewares: [
      (middlewares, _server) => {
        middlewares.unshift(serveData);
        return middlewares;
      },
    ],
  },
});

// Serve files from the `data` directory.
const serveData: RequestHandler = (req, res, next) => {
  if (req.method === 'GET' && parseUrl(req)?.pathname === '/__spawn-point') {
    readFile('src/SpawnPoints.json', 'utf8').then((json) => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(json);
    }).catch(() => {
      res.writeHead(500);
      res.end('{}');
    });
    return;
  }

  if (req.method === 'PUT' && parseUrl(req)?.pathname === '/__spawn-point') {
    let body = '';
    req.setEncoding('utf8');
    req.on('data', (chunk: string) => {
      body += chunk;
      if (body.length > 16_384)
        req.destroy(new Error('Spawn request too large'));
    });
    req.on('end', () => {
      void saveSpawnPoint(body, res);
    });
    req.on('error', () => {
      if (!res.headersSent)
        res.writeHead(413);
      res.end();
    });
    return;
  }

  if (req.method !== 'GET' && req.method !== 'HEAD') {
    next();
    return;
  }
  const matches = parseUrl(req)?.pathname?.match(/^\/data(\/.*)?$/);
  if (!matches) {
    next();
    return;
  }
  const storagePath = matches[1] || '';
  stat(`data${storagePath}`, (statError, stats) => {
    if (statError === null) {
      streamLocalData();
      return;
    }

    const remoteBaseURL = process.env.PUBLIC_STORAGE_URL;
    if (remoteBaseURL !== undefined && remoteBaseURL.length > 0) {
      res.writeHead(302, { Location: `${remoteBaseURL.replace(/\/$/, '')}${storagePath}` });
      res.end();
    } else {
      streamLocalData();
    }
  });

  function streamLocalData() {
    // The `send` package handles Range requests, conditional GET,
    // ETag generation, Cache-Control, Last-Modified, and more.
    const stream = send(req, storagePath, {
      index: false,
      root: 'data',
    });
    stream.on(
      'directory',
      function handleDirectory(
        this: send.SendStream,
        res: ServerResponse,
        path: string,
      ) {
        // Print directory listing
        readdir(path, (err, list) => {
          if (err) return this.error(500, err);
          const filtered = list.filter((file) => !file.startsWith('.'));
          if (filtered.length === 0) return this.error(404);
          res.setHeader('Content-Type', 'text/plain; charset=UTF-8');
          res.end(`${filtered.join('\n')}\n`);
        });
      },
    );
    stream.pipe(res);
  }
};

async function saveSpawnPoint(body: string, res: ServerResponse): Promise<void> {
  try {
    const request = JSON.parse(body) as { sceneId?: unknown; matrix?: unknown };
    const sceneId = request.sceneId;
    const matrix = request.matrix;
    if (typeof sceneId !== 'string' || !/^[a-z0-9/_-]+$/i.test(sceneId)) {
      res.writeHead(400);
      res.end('Invalid scene id');
      return;
    }
    if (!Array.isArray(matrix) || matrix.length !== 16 || !matrix.every(Number.isFinite)) {
      res.writeHead(400);
      res.end('Invalid camera matrix');
      return;
    }

    const spawnPath = 'src/SpawnPoints.json';
    let spawns: Record<string, number[]> = {};
    try {
      spawns = JSON.parse(await readFile(spawnPath, 'utf8'));
    } catch (error: unknown) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT')
        throw error;
    }
    spawns[sceneId] = matrix;
    await writeFile(spawnPath, `${JSON.stringify(spawns, null, 2)}\n`, 'utf8');
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end('{"saved":true}');
  } catch (error: unknown) {
    console.error('Failed to save spawn point:', error);
    res.writeHead(500);
    res.end('Failed to save spawn point');
  }
}
