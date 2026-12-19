import { ReadonlyMat4 } from 'gl-matrix';
import { FMDL, FSHP_Mesh, FVTX } from './bfres.js';
import { AttributeFormat, IndexFormat } from './nngfx_enum.js';
import { CameraCollisionMesh } from '../CameraCollisionMesh.js';

function readPositions(fvtx: FVTX): Float32Array | null {
    const attribute = fvtx.vertexAttributes.find((attribute) => attribute.name === '_p0');
    if (attribute === undefined)
        return null;
    const buffer = fvtx.vertexBuffers[attribute.bufferIndex];
    if (buffer === undefined || buffer.stride === 0)
        return null;

    const count = buffer.data.byteLength / buffer.stride;
    const output = new Float32Array(count * 3);
    const view = buffer.data.createDataView();
    if (attribute.format === AttributeFormat._32_32_32_Float || attribute.format === AttributeFormat._32_32_32_32_Float) {
        for (let i = 0; i < count; i++) {
            output[i * 3] = view.getFloat32(i * buffer.stride + attribute.offset, true);
            output[i * 3 + 1] = view.getFloat32(i * buffer.stride + attribute.offset + 4, true);
            output[i * 3 + 2] = view.getFloat32(i * buffer.stride + attribute.offset + 8, true);
        }
        return output;
    }
    return null;
}

function readIndices(mesh: FSHP_Mesh): ArrayLike<number> | null {
    if (mesh.offset !== 0 || mesh.count % 3 !== 0)
        return null;
    const view = mesh.indexBufferData.createDataView();
    if (mesh.indexFormat === IndexFormat.Uint8) {
        const indices = new Array<number>(mesh.count);
        for (let i = 0; i < indices.length; i++) indices[i] = view.getUint8(i);
        return indices;
    }
    if (mesh.indexFormat === IndexFormat.Uint16) {
        const indices = new Array<number>(mesh.count);
        for (let i = 0; i < indices.length; i++) indices[i] = view.getUint16(i * 2, true);
        return indices;
    }
    if (mesh.indexFormat === IndexFormat.Uint32) {
        const indices = new Array<number>(mesh.count);
        for (let i = 0; i < indices.length; i++) indices[i] = view.getUint32(i * 4, true);
        return indices;
    }
    return null;
}

export function createFVTXCameraCollisionMesh(fvtx: FVTX, mesh: FSHP_Mesh, matrix: ReadonlyMat4, visible?: () => boolean): CameraCollisionMesh | null {
    const vertices = readPositions(fvtx);
    const indices = readIndices(mesh);
    if (vertices === null || indices === null || indices.length === 0)
        return null;
    return { vertices, indices, matrix, visible };
}

export function createFRESCameraCollisionMeshes(fmdl: FMDL, matrixForShape: (shapeIndex: number) => ReadonlyMat4 | undefined, visible?: () => boolean): CameraCollisionMesh[] {
    const meshes: CameraCollisionMesh[] = [];
    for (let i = 0; i < fmdl.fshp.length; i++) {
        const shape = fmdl.fshp[i];
        const fvtx = fmdl.fvtx[shape.vertexIndex];
        const vertices = readPositions(fvtx);
        if (vertices === null)
            continue;
        for (const submesh of shape.mesh) {
            const indices = readIndices(submesh);
            if (indices === null || indices.length === 0)
                continue;
            meshes.push({ vertices, indices, matrixForFrame: () => matrixForShape(i), visible });
        }
    }
    return meshes;
}
