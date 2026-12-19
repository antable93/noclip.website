import { ReadonlyMat4, ReadonlyVec3, vec3 } from 'gl-matrix';
import { CameraCollision } from './Camera.js';
import { rayTriangleIntersect } from './MathHelpers.js';

const scratchDirection = vec3.create();
const scratchV0 = vec3.create();
const scratchV1 = vec3.create();
const scratchV2 = vec3.create();
const scratchTransformed = vec3.create();

export class TriangleMeshCameraCollision implements CameraCollision {
    private triangles: number[] = [];

    public addTriangle(a: ReadonlyVec3, b: ReadonlyVec3, c: ReadonlyVec3, worldMatrix: ReadonlyMat4 | null = null): void {
        if (worldMatrix !== null) {
            vec3.transformMat4(scratchTransformed, a, worldMatrix);
            this.triangles.push(scratchTransformed[0], scratchTransformed[1], scratchTransformed[2]);
            vec3.transformMat4(scratchTransformed, b, worldMatrix);
            this.triangles.push(scratchTransformed[0], scratchTransformed[1], scratchTransformed[2]);
            vec3.transformMat4(scratchTransformed, c, worldMatrix);
            this.triangles.push(scratchTransformed[0], scratchTransformed[1], scratchTransformed[2]);
        } else {
            this.triangles.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
        }
    }

    public addIndexedTriangles(vertices: Float32Array, indices: ArrayLike<number>, indexOffset: number, indexCount: number, vertexStride: number = 3, worldMatrix: ReadonlyMat4 | null = null): void {
        for (let i = indexOffset; i < indexOffset + indexCount; i += 3) {
            const ia = indices[i] * vertexStride;
            const ib = indices[i + 1] * vertexStride;
            const ic = indices[i + 2] * vertexStride;
            vec3.set(scratchV0, vertices[ia], vertices[ia + 1], vertices[ia + 2]);
            vec3.set(scratchV1, vertices[ib], vertices[ib + 1], vertices[ib + 2]);
            vec3.set(scratchV2, vertices[ic], vertices[ic + 1], vertices[ic + 2]);
            this.addTriangle(scratchV0, scratchV1, scratchV2, worldMatrix);
        }
    }

    public get triangleCount(): number {
        return this.triangles.length / 9;
    }

    public lineCheck(p0: ReadonlyVec3, p1: ReadonlyVec3): boolean {
        vec3.sub(scratchDirection, p1, p0);
        const segmentMinX = Math.min(p0[0], p1[0]);
        const segmentMinY = Math.min(p0[1], p1[1]);
        const segmentMinZ = Math.min(p0[2], p1[2]);
        const segmentMaxX = Math.max(p0[0], p1[0]);
        const segmentMaxY = Math.max(p0[1], p1[1]);
        const segmentMaxZ = Math.max(p0[2], p1[2]);

        for (let i = 0; i < this.triangles.length; i += 9) {
            if (segmentMaxX < Math.min(this.triangles[i], this.triangles[i + 3], this.triangles[i + 6]) ||
                segmentMinX > Math.max(this.triangles[i], this.triangles[i + 3], this.triangles[i + 6]) ||
                segmentMaxY < Math.min(this.triangles[i + 1], this.triangles[i + 4], this.triangles[i + 7]) ||
                segmentMinY > Math.max(this.triangles[i + 1], this.triangles[i + 4], this.triangles[i + 7]) ||
                segmentMaxZ < Math.min(this.triangles[i + 2], this.triangles[i + 5], this.triangles[i + 8]) ||
                segmentMinZ > Math.max(this.triangles[i + 2], this.triangles[i + 5], this.triangles[i + 8]))
                continue;

            vec3.set(scratchV0, this.triangles[i], this.triangles[i + 1], this.triangles[i + 2]);
            vec3.set(scratchV1, this.triangles[i + 3], this.triangles[i + 4], this.triangles[i + 5]);
            vec3.set(scratchV2, this.triangles[i + 6], this.triangles[i + 7], this.triangles[i + 8]);
            const t = rayTriangleIntersect(null, p0, scratchDirection, scratchV0, scratchV1, scratchV2);
            if (t > 0 && t <= 1)
                return true;
            const tFlipped = rayTriangleIntersect(null, p0, scratchDirection, scratchV0, scratchV2, scratchV1);
            if (tFlipped > 0 && tFlipped <= 1)
                return true;
        }
        return false;
    }
}
