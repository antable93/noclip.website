import { mat4, ReadonlyMat4, ReadonlyVec3, vec3 } from 'gl-matrix';
import { CameraCollision } from './Camera.js';
import { AABB } from './Geometry.js';
import { rayTriangleIntersect } from './MathHelpers.js';

export interface CameraCollisionMesh {
    vertices: Float32Array;
    indices: ArrayLike<number>;
    matrix?: ReadonlyMat4;
    matrixForFrame?: () => ReadonlyMat4 | undefined;
    visible?: () => boolean;
}

const p0m = vec3.create();
const p1m = vec3.create();
const dir = vec3.create();
const a = vec3.create();
const b = vec3.create();
const c = vec3.create();
const segmentAABB = new AABB();
const transformedAABB = new AABB();

function meshAABB(mesh: CameraCollisionMesh): AABB {
    const bounds = new AABB();
    vec3.set(bounds.min, Infinity, Infinity, Infinity);
    vec3.set(bounds.max, -Infinity, -Infinity, -Infinity);
    for (let i = 0; i < mesh.vertices.length; i += 3) {
        bounds.min[0] = Math.min(bounds.min[0], mesh.vertices[i]);
        bounds.min[1] = Math.min(bounds.min[1], mesh.vertices[i + 1]);
        bounds.min[2] = Math.min(bounds.min[2], mesh.vertices[i + 2]);
        bounds.max[0] = Math.max(bounds.max[0], mesh.vertices[i]);
        bounds.max[1] = Math.max(bounds.max[1], mesh.vertices[i + 1]);
        bounds.max[2] = Math.max(bounds.max[2], mesh.vertices[i + 2]);
    }
    return bounds;
}

function segmentIntersectsAABB(p0: ReadonlyVec3, p1: ReadonlyVec3, bounds: AABB): boolean {
    let tMin = 0, tMax = 1;
    for (let axis = 0; axis < 3; axis++) {
        const start = p0[axis], delta = p1[axis] - start;
        const min = bounds.min[axis], max = bounds.max[axis];
        if (Math.abs(delta) < 1e-10) {
            if (start < min || start > max)
                return false;
        } else {
            let t0 = (min - start) / delta, t1 = (max - start) / delta;
            if (t0 > t1) {
                const tmp = t0; t0 = t1; t1 = tmp;
            }
            tMin = Math.max(tMin, t0);
            tMax = Math.min(tMax, t1);
            if (tMin > tMax)
                return false;
        }
    }
    return true;
}

export class TriangleMeshCameraCollision implements CameraCollision {
    private bounds: AABB[] = [];

    constructor(public meshes: CameraCollisionMesh[] = []) {
        const initialMeshes = meshes;
        this.meshes = [];
        for (const mesh of initialMeshes)
            this.addMesh(mesh);
    }

    public addMesh(mesh: CameraCollisionMesh): void {
        this.meshes.push(mesh);
        this.bounds.push(meshAABB(mesh));
    }

    public lineCheck(p0: ReadonlyVec3, p1: ReadonlyVec3): boolean {
        vec3.sub(dir, p1, p0);
        const lengthSq = vec3.squaredLength(dir);
        if (lengthSq === 0)
            return false;

        for (let m = 0; m < this.meshes.length; m++) {
            const mesh = this.meshes[m];
            if (mesh.visible !== undefined && !mesh.visible())
                continue;

            const matrix = mesh.matrixForFrame?.() ?? mesh.matrix;
            if (matrix !== undefined)
                transformedAABB.transform(this.bounds[m], matrix);
            else
                transformedAABB.copy(this.bounds[m]);
            if (!segmentIntersectsAABB(p0, p1, transformedAABB))
                continue;

            const localMatrix = matrix;
            let checkP0 = p0;
            let checkP1 = p1;
            if (localMatrix !== undefined) {
                const inverse = mat4.create();
                if (!mat4.invert(inverse, localMatrix))
                    continue;
                vec3.transformMat4(p0m, p0, inverse);
                vec3.transformMat4(p1m, p1, inverse);
                checkP0 = p0m;
                checkP1 = p1m;
            }
            vec3.sub(dir, checkP1, checkP0);

            for (let i = 0; i + 2 < mesh.indices.length; i += 3) {
                const ai = mesh.indices[i] * 3, bi = mesh.indices[i + 1] * 3, ci = mesh.indices[i + 2] * 3;
                vec3.set(a, mesh.vertices[ai], mesh.vertices[ai + 1], mesh.vertices[ai + 2]);
                vec3.set(b, mesh.vertices[bi], mesh.vertices[bi + 1], mesh.vertices[bi + 2]);
                vec3.set(c, mesh.vertices[ci], mesh.vertices[ci + 1], mesh.vertices[ci + 2]);
                const t = rayTriangleIntersect(null, checkP0, dir, a, b, c);
                const tBack = t > 0 ? -1 : rayTriangleIntersect(null, checkP0, dir, a, c, b);
                if ((t > 0 && t <= 1) || (tBack > 0 && tBack <= 1))
                    return true;
            }
        }
        return false;
    }
}

export function makeIndexedCollision(vertices: ArrayLike<number>, indices: ArrayLike<number>, matrix?: ReadonlyMat4, visible?: () => boolean): CameraCollisionMesh {
    return {
        vertices: vertices instanceof Float32Array ? vertices : Float32Array.from(vertices),
        indices,
        matrix,
        visible,
    };
}
