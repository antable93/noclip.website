
import { mat4, quat, ReadonlyMat4, ReadonlyVec3, ReadonlyVec4, vec3, vec4 } from 'gl-matrix';
import { AABB, Frustum } from './Geometry.js';
import { projectionMatrixConvertClipSpaceNearZ } from './gfx/helpers/ProjectionHelpers.js';
import { projectionMatrixReverseDepth } from './gfx/helpers/ReversedDepthHelpers.js';
import { GfxClipSpaceNearZ, GfxPlatform, GfxViewportOrigin } from './gfx/platform/GfxPlatform.js';
import InputManager from './InputManager.js';
import { calcUnitSphericalCoordinates, clampRange, getMatrixAxis, getMatrixAxisX, getMatrixAxisY, lerpAngle, Mat4Identity, MathConstants, projectionMatrixForCuboid, projectionMatrixForFrustum, rayTriangleIntersect, Vec3UnitY, Vec3Zero } from './MathHelpers.js';
import { GlobalSaveManager } from './SaveManager.js';
import { CameraAnimationManager, InterpolationStep, StudioPanel } from './Studio.js';
import { assert } from './util.js';
import { WebXRContext, WebXRInputManager } from './WebXR.js';
import { drawScreenSpaceBox, drawScreenSpaceText, getDebugOverlayCanvas2D } from './DebugJunk.js';

// TODO(jstpierre): All of the cameras and camera controllers need a pretty big overhaul.

export class Camera {
    public clipSpaceNearZ: GfxClipSpaceNearZ;

    // Converts to view space from world space.
    // Should be called viewFromWorldMatrix
    public viewMatrix = mat4.create();

    // The world matrix is the camera's model matrix -- that is, it converts from
    // view space to the abstract world space.
    // Should be called worldFromViewMatrix
    public worldMatrix = mat4.create();

    // Converts to (OpenGL) NDC/clip space from view space.
    // Should be called clipFromViewMatrix
    public projectionMatrix = mat4.create();

    // Combined view/projection matrix, using our new naming convention.
    public clipFromWorldMatrix = mat4.create();

    // Camera's linear (aka positional) velocity. Instantaneous for the frame.
    public linearVelocity = vec3.create();

    public frustum = new Frustum();
    
    public static DefaultFovY = MathConstants.TAU / 6;
    public fovY: number = Camera.DefaultFovY;

    public aspect: number;
    public isOrthographic: boolean = false;

    // Frustum configuration.
    public left: number;
    public right: number;
    public bottom: number;
    public top: number;
    public near: number;
    public far: number;

    private forceInfiniteFarPlane: boolean = false;

    public identity(): void {
        mat4.identity(this.worldMatrix);
        mat4.identity(this.viewMatrix);
    }

    public worldMatrixUpdated(): void {
        mat4.invert(this.viewMatrix, this.worldMatrix);
        this.updateClipFromWorld();
    }

    public setPerspective(fovY: number, aspect: number, n: number, f: number = Infinity): void {
        this.fovY = fovY;
        this.aspect = aspect;
        this.isOrthographic = false;

        if (this.forceInfiniteFarPlane)
            f = Infinity;

        const nearY = Math.tan(fovY * 0.5) * n;
        const nearX = nearY * aspect;
        this.setFrustum(-nearX, nearX, -nearY, nearY, n, f);
    }

    public setOrthographic(orthoScaleY: number, aspect: number, n: number, f: number): void {
        this.aspect = aspect;
        this.isOrthographic = true;

        const nearY = orthoScaleY;
        const nearX = orthoScaleY * aspect;
        this.setFrustum(-nearX, nearX, -nearY, nearY, n, f);
    }

    public setClipPlanes(n: number, f: number = Infinity): void {
        if (this.isOrthographic) {
            // this.setOrthographic(this.orthoScaleY, this.aspect, n, f);
        } else {
            this.setPerspective(this.fovY, this.aspect, n, f);
        }
    }

    private updateClipFromWorld(): void {
        mat4.mul(this.clipFromWorldMatrix, this.projectionMatrix, this.viewMatrix);
        this.frustum.updateClipFrustum(this.clipFromWorldMatrix, this.clipSpaceNearZ);
    }

    public updateProjectionMatrix(): void {
        if (this.isOrthographic)
            projectionMatrixForCuboid(this.projectionMatrix, this.left, this.right, this.bottom, this.top, this.near, this.far);
        else
            projectionMatrixForFrustum(this.projectionMatrix, this.left, this.right, this.bottom, this.top, this.near, this.far);
        projectionMatrixReverseDepth(this.projectionMatrix);
        projectionMatrixConvertClipSpaceNearZ(this.projectionMatrix, this.clipSpaceNearZ, GfxClipSpaceNearZ.NegativeOne);

        this.updateClipFromWorld();
    }

    private setFrustum(left: number, right: number, bottom: number, top: number, near: number, far: number): void {
        this.left = left;
        this.right = right;
        this.bottom = bottom;
        this.top = top;
        this.near = near;
        this.far = far;
        this.updateProjectionMatrix();
    }

    public newFrame(): void {
    }
}

export function computeViewMatrix(out: mat4, camera: Camera): void {
    mat4.copy(out, camera.viewMatrix);
}

export function computeViewMatrixSkybox(out: mat4, camera: Camera): void {
    mat4.copy(out, camera.viewMatrix);
    out[12] = 0;
    out[13] = 0;
    out[14] = 0;
}

const scratchVec3a = vec3.create();
const scratchVec3b = vec3.create();
const scratchVec3c = vec3.create();
const scratchVec3d = vec3.create();
const scratchVec3e = vec3.create();
const scratchVec3f = vec3.create();
const scratchMat4 = mat4.create();
const scratchQuat = quat.create();

/**
 * Computes a view-space depth given {@param viewMatrix} and {@param aabb} in world-space.
 * 
 * This is computed by taking the depth of the center of the passed-in {@param aabb}.
 * 
 * The convention of "view-space depth" is that 0 is near plane, +z is further away.
 *
 * The returned value is not clamped to the near or far planes -- that is, the depth
 * value is less than zero if the camera is behind the point.
 *
 * The returned value can be passed directly to {@see GfxRenderInst.setSortKeyDepth},
 * which will clamp if the value is below 0.
 */
export function computeViewSpaceDepthFromWorldSpaceAABB(viewMatrix: ReadonlyMat4, aabb: AABB, v: vec3 = scratchVec3a): number {
    aabb.centerPoint(v);
    return computeViewSpaceDepthFromWorldSpacePoint(viewMatrix, v);
}

/**
 * Computes a view-space depth given {@param viewMatrix} and {@param v} in world-space.
 * 
 * The convention of "view-space depth" is that 0 is near plane, +z is further away.
 *
 * The returned value is not clamped to the near or far planes &mdash; that is, the depth
 * value is less than zero if the camera is behind the point.
 *
 * The returned value can be passed directly to {@see GfxRenderInst.setSortKeyDepth},
 * which will clamp if the value is below 0.
 */
export function computeViewSpaceDepthFromWorldSpacePoint(viewMatrix: ReadonlyMat4, v: ReadonlyVec3): number {
    return -(viewMatrix[2] * v[0] + viewMatrix[6] * v[1] + viewMatrix[10] * v[2] + viewMatrix[14]);
}

export function divideByW(dst: vec4, src: ReadonlyVec4): void {
    dst[0] = src[0] / src[3];
    dst[1] = src[1] / src[3];
    dst[2] = src[2] / src[3];
    dst[3] = 1.0;
}

export enum CameraUpdateResult {
    Unchanged,
    Changed,
    ImportantChange,
}

export interface CameraController {
    camera: Camera;
    forceUpdate: boolean;
    usePointerLock?: boolean;
    cameraUpdateForced(): void;
    update(inputManager: InputManager, dt: number, sceneTimeScale: number): CameraUpdateResult;
    setCollision?(collision: CameraCollision | null): void;
    setSceneMoveSpeedMult(v: number): void;
    getKeyMoveSpeed(): number | null;
    setKeyMoveSpeed(speed: number): void;
}

export interface CameraCollision {
    lineCheck(p0: ReadonlyVec3, p1: ReadonlyVec3): boolean;
    getClosestSurfacePoint?(position: ReadonlyVec3, dst: vec3): boolean;
    getFirstWalkableIntersection?(position: ReadonlyVec3, direction: ReadonlyVec3, dst: vec3): boolean;
    getRecommendedEyeHeight?(): number;
}

interface CameraCollisionMesh {
    positions: Float32Array;
    indices: Uint32Array;
    bbox: AABB;
}

export interface CameraCollisionMeshOptions {
    positionStride?: number;
    positionOffset?: number;
    indexOffset?: number;
    indexCount?: number;
    modelMatrix?: ReadonlyMat4;
}

export class StaticCameraCollision implements CameraCollision {
    private meshes: CameraCollisionMesh[] = [];
    private segmentDirection = vec3.create();
    private vertex0 = vec3.create();
    private vertex1 = vec3.create();
    private vertex2 = vec3.create();
    private segmentMin = vec3.create();
    private segmentMax = vec3.create();
    private segmentBBox = new AABB();
    private closestVertex0 = vec3.create();
    private closestVertex1 = vec3.create();
    private closestVertex2 = vec3.create();
    private closestPoint = vec3.create();
    private closestNormal = vec3.create();
    private fallbackPoint = vec3.create();

    public addMesh(positions: ArrayLike<number>, vertexCount: number, indices: ArrayLike<number>, options: CameraCollisionMeshOptions = {}): void {
        const positionStride = options.positionStride ?? 3;
        const positionOffset = options.positionOffset ?? 0;
        const indexOffset = options.indexOffset ?? 0;
        const indexCount = options.indexCount ?? indices.length - indexOffset;
        if (vertexCount === 0 || indexCount === 0)
            return;

        const worldPositions = new Float32Array(vertexCount * 3);
        for (let i = 0; i < vertexCount; i++) {
            const src = positionOffset + i * positionStride;
            const dst = i * 3;
            vec3.set(this.vertex0, positions[src], positions[src + 1], positions[src + 2]);
            if (options.modelMatrix !== undefined)
                vec3.transformMat4(this.vertex0, this.vertex0, options.modelMatrix);
            worldPositions[dst + 0] = this.vertex0[0];
            worldPositions[dst + 1] = this.vertex0[1];
            worldPositions[dst + 2] = this.vertex0[2];
        }

        const worldIndices = new Uint32Array(indexCount);
        for (let i = 0; i < indexCount; i++)
            worldIndices[i] = indices[indexOffset + i];

        const bbox = new AABB();
        for (let i = 0; i < indexCount; i++) {
            const offs = worldIndices[i] * 3;
            bbox.unionPoint(worldPositions.subarray(offs, offs + 3));
        }
        this.meshes.push({ positions: worldPositions, indices: worldIndices, bbox });
    }

    public lineCheck(p0: ReadonlyVec3, p1: ReadonlyVec3): boolean {
        vec3.sub(this.segmentDirection, p1, p0);
        vec3.min(this.segmentMin, p0, p1);
        vec3.max(this.segmentMax, p0, p1);
        this.segmentBBox.set(this.segmentMin[0], this.segmentMin[1], this.segmentMin[2],
            this.segmentMax[0], this.segmentMax[1], this.segmentMax[2]);

        for (const mesh of this.meshes) {
            if (!AABB.intersect(this.segmentBBox, mesh.bbox))
                continue;
            for (let i = 0; i + 2 < mesh.indices.length; i += 3) {
                const a = mesh.indices[i] * 3, b = mesh.indices[i + 1] * 3, c = mesh.indices[i + 2] * 3;
                vec3.set(this.vertex0, mesh.positions[a], mesh.positions[a + 1], mesh.positions[a + 2]);
                vec3.set(this.vertex1, mesh.positions[b], mesh.positions[b + 1], mesh.positions[b + 2]);
                vec3.set(this.vertex2, mesh.positions[c], mesh.positions[c + 1], mesh.positions[c + 2]);
                const t = rayTriangleIntersect(null, p0, this.segmentDirection, this.vertex0, this.vertex1, this.vertex2);
                if (t > 0.0 && t <= 1.0)
                    return true;
                const tFlipped = rayTriangleIntersect(null, p0, this.segmentDirection, this.vertex0, this.vertex2, this.vertex1);
                if (tFlipped > 0.0 && tFlipped <= 1.0)
                    return true;
            }
        }
        return false;
    }

    public getClosestSurfacePoint(position: ReadonlyVec3, dst: vec3): boolean {
        let closestDistanceSquared = Infinity;
        let fallbackDistanceSquared = Infinity;
        let foundWalkableSurface = false;

        for (const mesh of this.meshes) {
            for (let i = 0; i + 2 < mesh.indices.length; i += 3) {
                const a = mesh.indices[i] * 3, b = mesh.indices[i + 1] * 3, c = mesh.indices[i + 2] * 3;
                vec3.set(this.closestVertex0, mesh.positions[a], mesh.positions[a + 1], mesh.positions[a + 2]);
                vec3.set(this.closestVertex1, mesh.positions[b], mesh.positions[b + 1], mesh.positions[b + 2]);
                vec3.set(this.closestVertex2, mesh.positions[c], mesh.positions[c + 1], mesh.positions[c + 2]);
                this.closestPointOnTriangle(this.closestPoint, position, this.closestVertex0, this.closestVertex1, this.closestVertex2);
                const distanceSquared = vec3.squaredDistance(position, this.closestPoint);

                if (distanceSquared < fallbackDistanceSquared) {
                    fallbackDistanceSquared = distanceSquared;
                    vec3.copy(this.fallbackPoint, this.closestPoint);
                }

                vec3.sub(this.vertex0, this.closestVertex1, this.closestVertex0);
                vec3.sub(this.vertex1, this.closestVertex2, this.closestVertex0);
                vec3.cross(this.closestNormal, this.vertex0, this.vertex1);
                const normalLength = vec3.length(this.closestNormal);
                if (normalLength === 0 || Math.abs(this.closestNormal[1]) < normalLength * 0.25)
                    continue;

                if (distanceSquared < closestDistanceSquared) {
                    foundWalkableSurface = true;
                    closestDistanceSquared = distanceSquared;
                    vec3.copy(dst, this.closestPoint);
                }
            }
        }

        if (foundWalkableSurface)
            return true;
        if (fallbackDistanceSquared !== Infinity) {
            vec3.copy(dst, this.fallbackPoint);
            return true;
        }
        return false;
    }

    public getFirstWalkableIntersection(position: ReadonlyVec3, direction: ReadonlyVec3, dst: vec3): boolean {
        let closestT = Infinity;
        let nearestT = Infinity;
        const fallback = this.fallbackPoint;
        for (const mesh of this.meshes) {
            for (let i = 0; i + 2 < mesh.indices.length; i += 3) {
                const a = mesh.indices[i] * 3, b = mesh.indices[i + 1] * 3, c = mesh.indices[i + 2] * 3;
                vec3.set(this.closestVertex0, mesh.positions[a], mesh.positions[a + 1], mesh.positions[a + 2]);
                vec3.set(this.closestVertex1, mesh.positions[b], mesh.positions[b + 1], mesh.positions[b + 2]);
                vec3.set(this.closestVertex2, mesh.positions[c], mesh.positions[c + 1], mesh.positions[c + 2]);

                vec3.sub(this.vertex0, this.closestVertex1, this.closestVertex0);
                vec3.sub(this.vertex1, this.closestVertex2, this.closestVertex0);
                vec3.cross(this.closestNormal, this.vertex0, this.vertex1);
                const normalLength = vec3.length(this.closestNormal);
                if (normalLength === 0 || Math.abs(this.closestNormal[1]) < normalLength * 0.25)
                    continue;

                let t = rayTriangleIntersect(null, position, direction, this.closestVertex0, this.closestVertex1, this.closestVertex2);
                if (t <= 0)
                    t = rayTriangleIntersect(null, position, direction, this.closestVertex0, this.closestVertex2, this.closestVertex1);
                if (t > 0 && t < closestT) {
                    if (t < nearestT) {
                        nearestT = t;
                        vec3.scaleAndAdd(fallback, position, direction, t);
                    }
                    if (t * vec3.length(direction) > 5) {
                        closestT = t;
                        vec3.scaleAndAdd(dst, position, direction, t);
                    }
                }
            }
        }
        if (closestT !== Infinity)
            return true;
        if (nearestT !== Infinity) {
            vec3.copy(dst, fallback);
            return true;
        }
        return false;
    }

    public getRecommendedEyeHeight(): number {
        if (this.meshes.length === 0)
            return 1.7;

        const sceneMin = vec3.create();
        const sceneMax = vec3.create();
        vec3.set(sceneMin, Infinity, Infinity, Infinity);
        vec3.set(sceneMax, -Infinity, -Infinity, -Infinity);
        for (const mesh of this.meshes) {
            vec3.min(sceneMin, sceneMin, mesh.bbox.min);
            vec3.max(sceneMax, sceneMax, mesh.bbox.max);
        }
        return Math.max(1.7, vec3.distance(sceneMin, sceneMax) / 500);
    }

    private closestPointOnTriangle(dst: vec3, point: ReadonlyVec3, a: ReadonlyVec3, b: ReadonlyVec3, c: ReadonlyVec3): void {
        const ab = this.segmentMin;
        const ac = this.segmentMax;
        vec3.sub(ab, b, a);
        vec3.sub(ac, c, a);
        vec3.sub(this.vertex0, point, a);
        const d1 = vec3.dot(ab, this.vertex0);
        const d2 = vec3.dot(ac, this.vertex0);
        if (d1 <= 0 && d2 <= 0) {
            vec3.copy(dst, a);
            return;
        }

        vec3.sub(this.vertex0, point, b);
        const d3 = vec3.dot(ab, this.vertex0);
        const d4 = vec3.dot(ac, this.vertex0);
        if (d3 >= 0 && d4 <= d3) {
            vec3.copy(dst, b);
            return;
        }

        const vc = d1 * d4 - d3 * d2;
        if (vc <= 0 && d1 >= 0 && d3 <= 0) {
            vec3.scaleAndAdd(dst, a, ab, d1 / (d1 - d3));
            return;
        }

        vec3.sub(this.vertex0, point, c);
        const d5 = vec3.dot(ab, this.vertex0);
        const d6 = vec3.dot(ac, this.vertex0);
        if (d6 >= 0 && d5 <= d6) {
            vec3.copy(dst, c);
            return;
        }

        const vb = d5 * d2 - d1 * d6;
        if (vb <= 0 && d2 >= 0 && d6 <= 0) {
            vec3.scaleAndAdd(dst, a, ac, d2 / (d2 - d6));
            return;
        }

        const va = d3 * d6 - d5 * d4;
        if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
            vec3.sub(this.vertex0, c, b);
            vec3.scaleAndAdd(dst, b, this.vertex0, (d4 - d3) / ((d4 - d3) + (d5 - d6)));
            return;
        }

        const denom = 1 / (va + vb + vc);
        vec3.copy(dst, a);
        vec3.scaleAndAdd(dst, dst, ab, vb * denom);
        vec3.scaleAndAdd(dst, dst, ac, vc * denom);
    }
}

export interface CameraControllerClass {
    new(): CameraController;
}

// Movement speeds have been designed for a 60fps experience.
const FPS = 1000/60;

function mat33mul(dst: mat4, a: ReadonlyMat4, b: ReadonlyMat4): void {
    const b00 = b[0] , b10 = b[1] , b20 = b[2],
          b01 = b[4] , b11 = b[5] , b21 = b[6],
          b02 = b[8] , b12 = b[9] , b22 = b[10];

    const a00 = a[0], a01 = a[4], a02 = a[8];
    dst[0]  = a00*b00 + a01*b10 + a02*b20;
    dst[4]  = a00*b01 + a01*b11 + a02*b21;
    dst[8]  = a00*b02 + a01*b12 + a02*b22;

    const a10 = a[1], a11 = a[5], a12 = a[9];
    dst[1]  = a10*b00 + a11*b10 + a12*b20;
    dst[5]  = a10*b01 + a11*b11 + a12*b21;
    dst[9]  = a10*b02 + a11*b12 + a12*b22;

    const a20 = a[2], a21 = a[6], a22 = a[10];
    dst[2]  = a20*b00 + a21*b10 + a22*b20;
    dst[6]  = a20*b01 + a21*b11 + a22*b21;
    dst[10] = a20*b02 + a21*b12 + a22*b22;
}

export class FPSCameraController implements CameraController {
    public camera: Camera;
    public forceUpdate: boolean = false;
    public useWorldUp: boolean = true;
    public usePointerLock: boolean = true;
    protected isWalkMode: boolean = false;
    public onkeymovespeed: () => void = () => {};

    private linearMoveDir = vec3.create();
    private rotateAngles = vec3.create();

    private keyMoveSpeed = 60;
    private keyMoveFastMult = 5;
    private keyMoveSlowMult = 0.1;
    private linearMoveAcceleration = 1/5;
    private keyMoveDrag = 0.8;
    private keyAngleChangeVelFast = 0.1;
    private keyAngleChangeVelSlow = 0.02;
    public isHoverModeAvailable = true;
    private isInHoverMode = false;

    private mouseLookSpeed = 500;
    private isMoving = false;
    protected collision: CameraCollision | null = null;

    public sceneMoveSpeedMult = 1;

    public cameraUpdateForced(): void {
        vec3.zero(this.linearMoveDir);
    }

    public setSceneMoveSpeedMult(v: number): void {
        this.sceneMoveSpeedMult = v;
    }

    public setKeyMoveSpeed(speed: number): void {
        this.keyMoveSpeed = Math.max(speed, 1);
    }

    public getKeyMoveSpeed(): number {
        return this.keyMoveSpeed;
    }

    public setCollision(collision: CameraCollision | null): void {
        this.collision = collision;
        this.cameraUpdateForced();
    }

    public update(inputManager: InputManager, dt: number): CameraUpdateResult {
        const camera = this.camera;
        let updated = false;

        if (inputManager.isKeyDown('KeyB')) {
            mat4.identity(camera.worldMatrix);
            this.cameraUpdateForced();
            updated = true;
        }

        const isShiftPressed = inputManager.isKeyDown('ShiftLeft') || inputManager.isKeyDown('ShiftRight');
        const isSlashPressed = inputManager.isKeyDown('IntlBackslash') || inputManager.isKeyDown('Backslash');

        const keyMoveMult =
            isShiftPressed ? this.keyMoveFastMult :
            isSlashPressed ? this.keyMoveSlowMult :
            1;

        const keyMoveSpeedCap = this.keyMoveSpeed * keyMoveMult;

        const linearMoveVelocity = keyMoveSpeedCap * this.linearMoveAcceleration;
        const linearMoveDir = this.linearMoveDir;

        const keyMoveThreshold = 0.1;

        if (inputManager.isKeyDown('KeyW') || (!this.isWalkMode && inputManager.isKeyDown('ArrowUp')) || (!this.isWalkMode && (inputManager.buttons & 3) === 3)) {
            linearMoveDir[2] = clampRange(linearMoveDir[2] - linearMoveVelocity, keyMoveSpeedCap);
        } else if (inputManager.isKeyDown('KeyS') || (!this.isWalkMode && inputManager.isKeyDown('ArrowDown'))) {
            linearMoveDir[2] = clampRange(linearMoveDir[2] + linearMoveVelocity, keyMoveSpeedCap);
        } else if (Math.abs(linearMoveDir[2]) >= keyMoveThreshold) {
            linearMoveDir[2] *= this.keyMoveDrag;
            if (Math.abs(linearMoveDir[2]) < keyMoveThreshold) { linearMoveDir[2] = 0.0; }
        }

        linearMoveDir[2] += -inputManager.getPinchDeltaDist() * linearMoveVelocity;

        if (inputManager.isKeyDown('KeyA') || (!this.isWalkMode && inputManager.isKeyDown('ArrowLeft'))) {
            linearMoveDir[0] = clampRange(linearMoveDir[0] - linearMoveVelocity, keyMoveSpeedCap);
        } else if (inputManager.isKeyDown('KeyD') || (!this.isWalkMode && inputManager.isKeyDown('ArrowRight'))) {
            linearMoveDir[0] = clampRange(linearMoveDir[0] + linearMoveVelocity, keyMoveSpeedCap);
        } else if (Math.abs(linearMoveDir[0]) >= keyMoveThreshold) {
            linearMoveDir[0] *= this.keyMoveDrag;
            if (Math.abs(linearMoveDir[0]) < keyMoveThreshold) linearMoveDir[0] = 0.0;
        }

        linearMoveDir[0] += -inputManager.getTouchDeltaX() * linearMoveVelocity;

        const swapQE = GlobalSaveManager.loadSetting<boolean>('SwapQE', false);
        const keyDownQE = swapQE ? 'KeyE' : 'KeyQ';
        const keyUpQE = swapQE ? 'KeyQ' : 'KeyE';

        if (!this.isWalkMode && (inputManager.isKeyDown(keyDownQE) || inputManager.isKeyDown('PageDown') || (inputManager.isKeyDown('ControlLeft') && inputManager.isKeyDown('Space')) || inputManager.isKeyDown('KeyC'))) {
            linearMoveDir[1] = clampRange(linearMoveDir[1] - linearMoveVelocity, keyMoveSpeedCap);
        } else if (!this.isWalkMode && (inputManager.isKeyDown(keyUpQE) || inputManager.isKeyDown('PageUp') || inputManager.isKeyDown('Space'))) {
            linearMoveDir[1] = clampRange(linearMoveDir[1] + linearMoveVelocity, keyMoveSpeedCap);
        } else if (Math.abs(linearMoveDir[1]) >= keyMoveThreshold) {
            linearMoveDir[1] *= this.keyMoveDrag;
            if (Math.abs(linearMoveDir[1]) < keyMoveThreshold) linearMoveDir[1] = 0.0;
        }

        linearMoveDir[1] += inputManager.getTouchDeltaY() * linearMoveVelocity;

        // Construct our basis
        const viewRight = scratchVec3b;
        const upAxis = scratchVec3c;
        const viewForward = scratchVec3d;
        getMatrixAxis(viewRight, upAxis, viewForward, camera.worldMatrix);

        if (this.useWorldUp) {
            vec3.copy(upAxis, Vec3UnitY);
        }

        // Hover Mode
        if (this.isHoverModeAvailable || this.isWalkMode) {
            if (inputManager.isKeyDownEventTriggered("KeyX")) {
                this.isInHoverMode = !this.isInHoverMode;
            }
            if (this.isInHoverMode || this.isWalkMode) {
                viewForward[1] = viewRight[1] = 0;
                vec3.normalize(viewForward, viewForward);
                vec3.normalize(viewRight, viewRight);
            }
        }

        const linearVelocity = camera.linearVelocity;
        if (!vec3.exactEquals(linearMoveDir, Vec3Zero)) {
            vec3.scale(linearVelocity, viewRight, linearMoveDir[0]);
            vec3.scaleAndAdd(linearVelocity, linearVelocity, viewForward, linearMoveDir[2]);
            vec3.scaleAndAdd(linearVelocity, linearVelocity, upAxis, linearMoveDir[1]);

            vec3.scale(linearVelocity, linearVelocity, this.sceneMoveSpeedMult * (dt / FPS));

            const oldPosition = scratchVec3e;
            const attemptedVelocity = scratchVec3f;
            const candidatePosition = scratchVec3a;
            vec3.set(oldPosition, camera.worldMatrix[12], camera.worldMatrix[13], camera.worldMatrix[14]);
            vec3.copy(attemptedVelocity, linearVelocity);
            vec3.add(candidatePosition, oldPosition, attemptedVelocity);

            if (this.isWalkMode && this.collision !== null && this.walkBodyCollides(oldPosition, candidatePosition)) {
                vec3.zero(linearVelocity);

                for (let axis = 0; axis < 3; axis++) {
                    vec3.copy(candidatePosition, oldPosition);
                    vec3.add(candidatePosition, candidatePosition, linearVelocity);
                    candidatePosition[axis] += attemptedVelocity[axis];

                    if (!this.walkBodyCollides(oldPosition, candidatePosition)) {
                        linearVelocity[axis] = attemptedVelocity[axis];
                    }
                }
            }

            if (!vec3.exactEquals(linearVelocity, Vec3Zero)) {
                camera.worldMatrix[12] += linearVelocity[0];
                camera.worldMatrix[13] += linearVelocity[1];
                camera.worldMatrix[14] += linearVelocity[2];
                updated = true;
            }
        } else {
            vec3.copy(linearVelocity, Vec3Zero);
        }

        const invertXMult = inputManager.invertX ? -1 : 1;
        const invertYMult = inputManager.invertY ? -1 : 1;
        const dx = this.isWalkMode ? 0 : inputManager.getMouseDeltaX() * (-1 / this.mouseLookSpeed) * invertXMult;
        const dy = this.isWalkMode ? 0 : inputManager.getMouseDeltaY() * (-1 / this.mouseLookSpeed) * invertYMult;

        const rotateAngles = this.rotateAngles;
        vec3.zero(rotateAngles);

        // Rotation around up axis (yaw)
        rotateAngles[0] += dx;

        // Rotation around view right (pitch)
        rotateAngles[1] += dy;

        // rotateAngles[2] is rotation around view forward (roll)

        const keyAngleChangeVel = isShiftPressed ? this.keyAngleChangeVelFast : this.keyAngleChangeVelSlow;
        if (inputManager.isKeyDown('KeyJ'))
            rotateAngles[0] += keyAngleChangeVel * invertXMult;
        else if (inputManager.isKeyDown('KeyL'))
            rotateAngles[0] -= keyAngleChangeVel * invertXMult;
        if (inputManager.isKeyDown('KeyI'))
            rotateAngles[1] += keyAngleChangeVel * invertYMult;
        else if (inputManager.isKeyDown('KeyK'))
            rotateAngles[1] -= keyAngleChangeVel * invertYMult;
        if (inputManager.isKeyDown('KeyU'))
            rotateAngles[2] -= keyAngleChangeVel;
        else if (inputManager.isKeyDown('KeyO'))
            rotateAngles[2] += keyAngleChangeVel;
        if (this.isWalkMode) {
            if (inputManager.isKeyDown('ArrowLeft'))
                rotateAngles[0] += keyAngleChangeVel * invertXMult;
            else if (inputManager.isKeyDown('ArrowRight'))
                rotateAngles[0] -= keyAngleChangeVel * invertXMult;
            if (inputManager.isKeyDown('ArrowUp'))
                rotateAngles[1] += keyAngleChangeVel * invertYMult;
            else if (inputManager.isKeyDown('ArrowDown'))
                rotateAngles[1] -= keyAngleChangeVel * invertYMult;
            rotateAngles[2] = 0;
        }

        if (!vec3.exactEquals(rotateAngles, Vec3Zero)) {
            // Construct our rotation matrix from our angle changes.
            mat4.rotate(scratchMat4, Mat4Identity, rotateAngles[0], upAxis);
            mat4.rotate(scratchMat4, scratchMat4, rotateAngles[1], viewRight);
            mat4.rotate(scratchMat4, scratchMat4, rotateAngles[2], viewForward);

            // Rotate the upper 3x3 without touching translation.
            mat33mul(camera.worldMatrix, scratchMat4, camera.worldMatrix);

            updated = true;

            if (Math.abs(rotateAngles[0]) < 0.0001) rotateAngles[0] = 0.0;
            if (Math.abs(rotateAngles[1]) < 0.0001) rotateAngles[1] = 0.0;
        }

        if (updated)
            this.isMoving = true;

        let important = false;
        if (this.isMoving && vec3.exactEquals(rotateAngles, Vec3Zero) && vec3.exactEquals(camera.linearVelocity, Vec3Zero)) {
            important = true;
            this.isMoving = false;
        }

        this.camera.isOrthographic = false;
        this.camera.worldMatrixUpdated();

        this.forceUpdate = false;

        return important ? CameraUpdateResult.ImportantChange : updated ? CameraUpdateResult.Changed : CameraUpdateResult.Unchanged;
    }

    protected walkBodyCollides(p0: ReadonlyVec3, p1: ReadonlyVec3): boolean {
        return this.collision !== null && this.collision.lineCheck(p0, p1);
    }
}

export class WalkCameraController extends FPSCameraController {
    public override isHoverModeAvailable = false;
    public override usePointerLock = false;
    protected override isWalkMode = true;

    private groundProbe = vec3.create();
    private groundBottom = vec3.create();
    private groundTop = vec3.create();
    private closestSurface = vec3.create();
    private walkForward = vec3.create();
    private walkRight = vec3.create();
    private bodyOffset = vec3.create();
    private bodyStart = vec3.create();
    private bodyEnd = vec3.create();

    private eyeHeight = 1.7;
    private verticalVelocity = 0;
    private grounded = false;

    constructor(private autoTeleportOnCollision = true) {
        super();
    }

    public override setCollision(collision: CameraCollision | null): void {
        super.setCollision(collision);
        if (collision !== null && this.camera !== undefined) {
            this.eyeHeight = collision.getRecommendedEyeHeight?.() ?? 1.7;
            this.verticalVelocity = 0;
            if (this.autoTeleportOnCollision)
                this.teleportToLevel();
        }
    }

    public teleportToLevel(): boolean {
        if (this.collision === null || this.camera === undefined)
            return false;

        vec3.set(this.groundProbe, this.camera.worldMatrix[12], this.camera.worldMatrix[13], this.camera.worldMatrix[14]);
        vec3.set(this.walkForward, 0, -1_000_000, 0);
        const hitWalkableSurface =
            (this.collision.getFirstWalkableIntersection?.(this.groundProbe, this.walkForward, this.closestSurface) === true) ||
            (this.collision.getClosestSurfacePoint?.(this.groundProbe, this.closestSurface) === true);
        if (hitWalkableSurface) {
            this.camera.worldMatrix[12] = this.closestSurface[0];
            this.camera.worldMatrix[13] = this.closestSurface[1] + this.eyeHeight;
            this.camera.worldMatrix[14] = this.closestSurface[2];
            this.setLevelOrientation();
            this.camera.worldMatrixUpdated();
            this.cameraUpdateForced();
            this.forceUpdate = true;
            return true;
        }

        vec3.copy(this.groundTop, this.groundProbe);
        vec3.set(this.groundBottom, this.groundProbe[0], this.groundProbe[1] - 1_000_000, this.groundProbe[2]);
        const floorY = this.findFloorY(this.groundTop, this.groundBottom);
        if (floorY === null)
            return false;

        this.camera.worldMatrix[13] = floorY + this.eyeHeight;
        this.setLevelOrientation();
        this.camera.worldMatrixUpdated();
        this.cameraUpdateForced();
        this.forceUpdate = true;
        return true;
    }

    public override update(inputManager: InputManager, dt: number): CameraUpdateResult {
        let result = super.update(inputManager, dt);
        if (this.collision === null)
            return result;

        if (this.grounded && inputManager.isKeyDownEventTriggered('Space')) {
            this.verticalVelocity = this.eyeHeight * 2.5;
            this.grounded = false;
        }

        const previousY = this.camera.worldMatrix[13];
        this.verticalVelocity -= (this.eyeHeight / 1.7) * 9.8 * (dt / 1000);
        let nextY = previousY + this.verticalVelocity * (dt / 1000);

        vec3.set(this.groundProbe, this.camera.worldMatrix[12], this.camera.worldMatrix[13], this.camera.worldMatrix[14]);
        vec3.set(this.groundTop, this.groundProbe[0], Math.max(previousY, nextY), this.groundProbe[2]);
        vec3.set(this.groundBottom, this.groundProbe[0], Math.min(nextY, previousY - this.eyeHeight * 3), this.groundProbe[2]);
        let floorY = this.findFloorY(this.groundTop, this.groundBottom);
        if (this.verticalVelocity > 0 && this.verticalVelocity * (dt / 1000) > 0.01) {
            vec3.set(this.bodyStart, this.camera.worldMatrix[12], previousY, this.camera.worldMatrix[14]);
            vec3.set(this.bodyEnd, this.camera.worldMatrix[12], nextY, this.camera.worldMatrix[14]);
            if (this.walkBodyCollides(this.bodyStart, this.bodyEnd)) {
                this.verticalVelocity = 0;
                nextY = previousY;
            }
            floorY = null;
        }

        if (floorY === null)
            this.grounded = false;
        else if (this.verticalVelocity <= 0) {
            nextY = Math.max(nextY, floorY + this.eyeHeight);
            this.verticalVelocity = 0;
            this.grounded = true;
        }

        if (Math.abs(nextY - this.camera.worldMatrix[13]) > 0.001) {
            this.camera.worldMatrix[13] = nextY;
            this.camera.worldMatrixUpdated();
            this.forceUpdate = true;
            result = CameraUpdateResult.Changed;
        }
        return result;
    }

    protected override walkBodyCollides(p0: ReadonlyVec3, p1: ReadonlyVec3): boolean {
        if (this.collision === null)
            return false;

        if (this.collision.lineCheck(p0, p1))
            return true;

        const radius = this.eyeHeight * 0.22;
        for (let i = 0; i < 8; i++) {
            const angle = i * Math.PI / 4;
            vec3.set(this.bodyOffset, Math.cos(angle) * radius, -this.eyeHeight * 0.55, Math.sin(angle) * radius);
            vec3.add(this.bodyStart, p0, this.bodyOffset);
            vec3.add(this.bodyEnd, p1, this.bodyOffset);
            if (this.collision.lineCheck(this.bodyStart, this.bodyEnd))
                return true;
        }
        return false;
    }

    private findFloorY(top: ReadonlyVec3, bottom: ReadonlyVec3): number | null {
        if (this.collision === null || !this.collision.lineCheck(top, bottom))
            return null;

        let above = top[1], below = bottom[1];
        for (let i = 0; i < 28; i++) {
            const middle = (above + below) * 0.5;
            vec3.set(this.groundProbe, top[0], middle, top[2]);
            if (this.collision.lineCheck(top, this.groundProbe))
                below = middle;
            else
                above = middle;
        }
        return (above + below) * 0.5;
    }

    private setLevelOrientation(): void {
        vec3.set(this.walkForward, -this.camera.worldMatrix[8], 0, -this.camera.worldMatrix[10]);
        if (vec3.squaredLength(this.walkForward) < 0.0001)
            vec3.set(this.walkForward, 0, 0, -1);
        vec3.normalize(this.walkForward, this.walkForward);
        vec3.cross(this.walkRight, this.walkForward, Vec3UnitY);
        vec3.normalize(this.walkRight, this.walkRight);

        this.camera.worldMatrix[0] = this.walkRight[0];
        this.camera.worldMatrix[1] = this.walkRight[1];
        this.camera.worldMatrix[2] = this.walkRight[2];
        this.camera.worldMatrix[4] = 0;
        this.camera.worldMatrix[5] = 1;
        this.camera.worldMatrix[6] = 0;
        this.camera.worldMatrix[8] = -this.walkForward[0];
        this.camera.worldMatrix[9] = 0;
        this.camera.worldMatrix[10] = -this.walkForward[2];
    }
}

export class StudioCameraController extends FPSCameraController {
    public isAnimationPlaying: boolean = false;
    private interpStep: InterpolationStep = new InterpolationStep();
    public override isHoverModeAvailable: boolean = false;

    constructor(private animationManager: CameraAnimationManager, private studioPanel: StudioPanel) {
        super();
    }

    public override update(inputManager: InputManager, dt: number): CameraUpdateResult {
        let result;

        if (this.isAnimationPlaying) {
            result = this.updateAnimation(dt);
            if (result === CameraUpdateResult.Changed)
                this.camera.worldMatrixUpdated();
            // Set result to unchanged to prevent needless savestate creation during playback.
            result = CameraUpdateResult.Unchanged;
        } else {
            result = super.update(inputManager, dt);

            this.studioPanel.drawWorldHelpers(this.camera.clipFromWorldMatrix);
        }

        return result;
    }

    public updateAnimation(dt: number): CameraUpdateResult {
        if (this.animationManager.isAnimationFinished()) {
            this.studioPanel.stopAnimation();
            return CameraUpdateResult.Unchanged;
        }

        this.animationManager.updateElapsedTime(dt);
        this.animationManager.getAnimFrame(this.interpStep);
        mat4.targetTo(this.camera.worldMatrix, this.interpStep.pos, this.interpStep.lookAtPos, Vec3UnitY);
        mat4.rotateZ(this.camera.worldMatrix, this.camera.worldMatrix, this.interpStep.bank);
        this.studioPanel.onAnimationAdvance(this.animationManager.getElapsedTimeSeconds());
        return CameraUpdateResult.Changed;
    }

    public setToPosition(setStep: InterpolationStep): void {
        mat4.targetTo(this.camera.worldMatrix, setStep.pos, setStep.lookAtPos, Vec3UnitY);
        mat4.rotateZ(this.camera.worldMatrix, this.camera.worldMatrix, setStep.bank);
        this.camera.worldMatrixUpdated();
    }
}

export class XRCameraController {
    public cameras: Camera[] = [];

    public offset = vec3.create();

    public worldScale: number = 70; // Roughly the size of Banjo in Banjo Kazooie

    public update(webXRContext: WebXRContext, xrInputManager: WebXRInputManager): boolean {
        if (!webXRContext.xrSession)
            return false;

        const cameraMoveSpeed = this.worldScale;
        const keyMovement = xrInputManager.getTranslationDelta();
        vec3.scale(keyMovement, keyMovement, cameraMoveSpeed);

        let updated = false;
        if (!vec3.exactEquals(keyMovement, Vec3Zero)) {            
            const viewMovementSpace = webXRContext.xrViewerSpace.getOffsetReferenceSpace(
                new XRRigidTransform(
                    new DOMPointReadOnly(keyMovement[0], 0, keyMovement[2], 1), {x:0, y:0, z:1.0, w: 1.0}));
            const pose = webXRContext.currentFrame.getPose(viewMovementSpace, webXRContext.xrLocalSpace);

            if (pose) {
                this.offset[0] += pose.transform.position.x;
                this.offset[1] += keyMovement[1];
                this.offset[2] += pose.transform.position.z;
            }

            updated = true;
        }

        // Ensure the number of XR cameras matches the number of views
        if (webXRContext.views.length !== this.cameras.length) {
            for (let i = this.cameras.length; i < webXRContext.views.length; i++)
                this.cameras.push(new Camera());
            this.cameras.length = webXRContext.views.length;
        }

        assert(this.cameras.length === webXRContext.views.length);
        for (let i = 0; i < this.cameras.length; i++) {
            const camera = this.cameras[i];
            const xrView = webXRContext.views[i];

            const cameraWorldMatrix = scratchMat4;
            mat4.copy(cameraWorldMatrix, xrView.transform.matrix);
            const cameraWorldMatrixTranslation = scratchVec3c;
            mat4.getTranslation(cameraWorldMatrixTranslation, cameraWorldMatrix);
            const originalViewTranslation = scratchVec3d;
            mat4.getTranslation(originalViewTranslation, cameraWorldMatrix);

            // Scale up view position and add offset
            const cameraScale = scratchVec3e;
            const cameraOrientation = scratchQuat;
            mat4.getScaling(cameraScale, cameraWorldMatrix);
            mat4.getRotation(cameraOrientation, cameraWorldMatrix);

            const cameraAdditionalOffset = scratchVec3f;
            vec3.copy(cameraAdditionalOffset, this.offset);
            vec3.sub(cameraAdditionalOffset, cameraAdditionalOffset, originalViewTranslation);
            vec3.scaleAndAdd(cameraWorldMatrixTranslation, cameraAdditionalOffset, cameraWorldMatrixTranslation, this.worldScale);

            mat4.fromRotationTranslationScale(cameraWorldMatrix, cameraOrientation, cameraWorldMatrixTranslation, cameraScale);
            mat4.copy(camera.worldMatrix, cameraWorldMatrix);

            camera.isOrthographic = false;

            // Unpack the projection matrix to get required parameters for setting clip / frustrum etc...
            const cameraProjectionMatrix = xrView.projectionMatrix;
            mat4.copy(camera.projectionMatrix, cameraProjectionMatrix);
            const fov = 2.0*Math.atan(1.0/cameraProjectionMatrix[5]);
            const aspect = cameraProjectionMatrix[5] / cameraProjectionMatrix[0];

            // WebXR doesn't automatically support EXT_clip_control when used with OpenGL. Convert for us.
            // https://github.com/immersive-web/webxr/issues/1442
            const vendorInfo = webXRContext.device.queryVendorInfo();
            if (vendorInfo.platform === GfxPlatform.WebGL2 && vendorInfo.clipSpaceNearZ === GfxClipSpaceNearZ.Zero)
                projectionMatrixConvertClipSpaceNearZ(camera.projectionMatrix, vendorInfo.clipSpaceNearZ, GfxClipSpaceNearZ.NegativeOne);

            // Extract camera properties
            // TODO(jstpierre): Just trust the original projection matrix
            camera.fovY = fov;
            camera.aspect = aspect;
            camera.worldMatrixUpdated();

            updated = true;
        }

        return updated;
    }
}

export class OrbitCameraController implements CameraController {
    public camera: Camera;
    public forceUpdate: boolean = false;
    public onkeymovespeed: () => void = () => {};

    public x: number = -Math.PI / 2;
    public y: number = 2;
    public z: number = -150;
    public zTarget: number = -150;
    public orbitSpeed: number = -0.05;
    public orbitXVel: number = 0;
    public xVel: number = 0;
    public yVel: number = 0;

    public translation = vec3.create();
    public txVel: number = 0;
    public tyVel: number = 0;

    public sceneMoveSpeedMult = 1;

    constructor(public shouldOrbit: boolean = false) {
    }

    public cameraUpdateForced(): void {
    }

    public deserialize(state: string): void {
    }

    public setSceneMoveSpeedMult(v: number): void {
        this.sceneMoveSpeedMult = v;
    }

    public setKeyMoveSpeed(speed: number): void {
    }

    public getKeyMoveSpeed(): number | null {
        return null;
    }

    public update(inputManager: InputManager, dt: number, sceneTimeScale: number): CameraUpdateResult {
        if (inputManager.isKeyDownEventTriggered('KeyR')) {
            this.shouldOrbit = !this.shouldOrbit;
        }

        if (inputManager.isKeyDownEventTriggered('Numpad5')) {
            this.shouldOrbit = false;
            this.xVel = this.yVel = 0;
        }

        if (inputManager.isKeyDownEventTriggered('KeyB')) {
            this.shouldOrbit = false;
            this.xVel = this.yVel = 0;
            this.txVel = this.tyVel = 0;
            this.xVel = this.yVel = 0;
            vec3.zero(this.translation);
        }

        const shouldOrbit = this.shouldOrbit;

        const invertXMult = inputManager.invertX ? -1 : 1;
        const invertYMult = inputManager.invertY ? -1 : 1;

        // Get new velocities from inputs.
        if (!!(inputManager.buttons & 4)) {
            this.txVel += inputManager.dx * (-10 - Math.min(this.z, 0.01)) / -5000;
            this.tyVel += inputManager.dy * (-10 - Math.min(this.z, 0.01)) /  5000;
        } else if (inputManager.isDragging()) {
            this.xVel += inputManager.dx / -200 * invertXMult;
            this.yVel += inputManager.dy / -200 * invertYMult;
        } else if (shouldOrbit) {
            if (Math.abs(this.xVel) < Math.abs(this.orbitSpeed))
                this.orbitXVel += (this.orbitSpeed * 1/50);
        }
        let keyVelX = 0, keyVelY = 0;
        if (inputManager.isKeyDown('KeyA'))
            keyVelX += 0.02;
        if (inputManager.isKeyDown('KeyD'))
            keyVelX -= 0.02;
        if (inputManager.isKeyDown('KeyW'))
            keyVelY += 0.02;
        if (inputManager.isKeyDown('KeyS'))
            keyVelY -= 0.02;
        const isShiftPressed = inputManager.isKeyDown('ShiftLeft') || inputManager.isKeyDown('ShiftRight');

        if (isShiftPressed) {
            this.xVel += -keyVelX;
            this.yVel += -keyVelY;
        } else {
            this.txVel += keyVelX;
            this.tyVel += -keyVelY;
        }

        this.orbitXVel = clampRange(this.orbitXVel, 2);
        this.xVel = clampRange(this.xVel, 2);
        this.yVel = clampRange(this.yVel, 2);

        let zTargetAdjAmt = inputManager.dz * 80.0;
        if (inputManager.isKeyDown('KeyQ'))
            zTargetAdjAmt -= 80.0;
        if (inputManager.isKeyDown('KeyE'))
            zTargetAdjAmt += 80.0;
        this.zTarget += zTargetAdjAmt * this.sceneMoveSpeedMult;
        if (this.zTarget > -10)
            this.zTarget = -10;
        let zTargetDelta = this.zTarget - this.z;

        const updated = this.forceUpdate || this.xVel !== 0 || this.orbitXVel !== 0 || this.yVel !== 0 || zTargetDelta !== 0 || this.txVel !== 0 || this.tyVel !== 0;
        if (updated) {
            // Apply velocities.
            const drag = (inputManager.isDragging() || isShiftPressed) ? 0.86 : 0.94;

            this.x += -(this.xVel + (this.orbitXVel * sceneTimeScale)) / 10;
            this.xVel *= drag;
            this.orbitXVel *= drag;

            this.y += -this.yVel / 10;
            this.yVel *= drag;

            this.txVel *= drag;
            this.tyVel *= drag;

            const kSpringZ = 0.1;
            this.z += zTargetDelta * kSpringZ;

            getMatrixAxisX(scratchVec3a, this.camera.worldMatrix);
            vec3.scaleAndAdd(this.translation, this.translation, scratchVec3a, this.txVel);

            getMatrixAxisY(scratchVec3a, this.camera.worldMatrix);
            vec3.scaleAndAdd(this.translation, this.translation, scratchVec3a, this.tyVel);

            const eyePos = scratchVec3a;
            calcUnitSphericalCoordinates(eyePos, this.x, this.y);
            vec3.scale(eyePos, eyePos, this.z);
            vec3.add(eyePos, eyePos, this.translation);
            this.camera.isOrthographic = false;
            mat4.targetTo(this.camera.worldMatrix, eyePos, this.translation, Vec3UnitY);
            this.camera.worldMatrixUpdated();
            this.forceUpdate = false;
        }

        // Don't bother updating the Orbit camera since we don't read it from URL.
        return CameraUpdateResult.Unchanged;
    }
}

function snapToMultIncr(n: number, incr: number): number {
    return Math.floor(n / incr) * incr + incr;
}

export class OrthoCameraController implements CameraController {
    public camera: Camera;
    public forceUpdate: boolean = false;
    public onkeymovespeed: () => void = () => {};

    public x: number = -Math.PI / 2;
    public y: number = 2;
    public z: number = -200;
    public zTarget: number = -200;
    public orbitSpeed: number = -0.05;
    public xTarget: number = this.x;
    public yTarget: number = this.y;

    public translation = vec3.create();
    public txVel: number = 0;
    public tyVel: number = 0;
    public shouldOrbit: boolean = false;
    private farPlane = 500000;
    private nearPlane = -this.farPlane;

    private sceneMoveSpeedMult = 1;

    constructor() {
    }

    public setSceneMoveSpeedMult(v: number): void {
        this.sceneMoveSpeedMult = v;
    }

    public cameraUpdateForced(): void {
    }

    public deserialize(state: string): void {
    }

    public setKeyMoveSpeed(speed: number): void {
    }

    public getKeyMoveSpeed(): number | null {
        return null;
    }

    public update(inputManager: InputManager, dt: number): CameraUpdateResult {
        if (inputManager.isKeyDownEventTriggered('KeyR')) {
            this.shouldOrbit = !this.shouldOrbit;
        }

        if (inputManager.isKeyDownEventTriggered('Numpad5')) {
            this.shouldOrbit = false;
        }

        if (inputManager.isKeyDownEventTriggered('Numpad8')) {
            // Top view.
            this.xTarget = -Math.PI * 0.5;
            this.yTarget = Math.PI - 0.001;
        }

        if (inputManager.isKeyDownEventTriggered('Numpad4')) {
            // Left view.
            this.xTarget = 0;
            this.yTarget = Math.PI * 0.5;
        }

        if (inputManager.isKeyDownEventTriggered('Numpad6')) {
            // Right view.
            this.xTarget = Math.PI;
            this.yTarget = Math.PI * 0.5;
        }

        if (inputManager.isKeyDownEventTriggered('Numpad2')) {
            // Front view.
            this.xTarget = -Math.PI * 0.5;
            this.yTarget = Math.PI * 0.5;
        }

        if (inputManager.isKeyDownEventTriggered('KeyB')) {
            this.txVel = this.tyVel = 0;
            vec3.zero(this.translation);
        }

        const shouldOrbit = this.shouldOrbit;

        const invertXMult = inputManager.invertX ? -1 : 1;
        const invertYMult = inputManager.invertY ? -1 : 1;

        // Get new velocities from inputs.
        if (!!(inputManager.buttons & 4)) {
            this.txVel += inputManager.dx * (-10 - Math.min(-this.z, 0.01)) / -5000;
            this.tyVel += inputManager.dy * (-10 - Math.min(-this.z, 0.01)) /  5000;
        } else if (inputManager.isDragging()) {
            this.xTarget += inputManager.dx / 200 * invertXMult;
            this.yTarget += inputManager.dy / 200 * invertYMult;
        } else if (shouldOrbit) {
            this.xTarget += this.orbitSpeed * 1/25;
        }

        let zTargetAdjAmt = inputManager.dz * 80.0;
        if (inputManager.isKeyDown('KeyQ'))
            zTargetAdjAmt -= 80.0;
        if (inputManager.isKeyDown('KeyE'))
            zTargetAdjAmt += 80.0;
        this.zTarget += zTargetAdjAmt;
        if (this.zTarget > -10)
            this.zTarget = -10;
        let zTargetDelta = this.zTarget - this.z;

        const isShiftPressed = inputManager.isKeyDown('ShiftLeft') || inputManager.isKeyDown('ShiftRight');
        if (!isShiftPressed) {
            if (inputManager.isKeyDown('KeyA'))
                this.txVel += 0.02;
            if (inputManager.isKeyDown('KeyD'))
                this.txVel -= 0.02;
            if (inputManager.isKeyDown('KeyW'))
                this.tyVel -= 0.02;
            if (inputManager.isKeyDown('KeyS'))
                this.tyVel += 0.02;
        } else {
            if (inputManager.isKeyDownEventTriggered('KeyA'))
                this.xTarget = snapToMultIncr(this.xTarget, +Math.PI / 4);
            if (inputManager.isKeyDownEventTriggered('KeyD'))
                this.xTarget = snapToMultIncr(this.xTarget, -Math.PI / 4);
            if (inputManager.isKeyDownEventTriggered('KeyW')) {
                this.yTarget = snapToMultIncr(this.yTarget, +Math.PI / 8);
                if (this.yTarget === Math.PI)
                    this.yTarget -= 0.001;
            }
            if (inputManager.isKeyDownEventTriggered('KeyS')) {
                this.yTarget = snapToMultIncr(this.yTarget - 0.001, -Math.PI / 8);
                if (this.yTarget === Math.PI)
                    this.yTarget += 0.001;
            }
        }

        this.xTarget = this.xTarget % MathConstants.TAU;
        this.yTarget = this.yTarget % MathConstants.TAU;

        const updated = this.forceUpdate || this.xTarget !== this.x || this.yTarget !== this.y || zTargetDelta !== 0 || this.txVel !== 0 || this.tyVel !== 0;
        if (updated) {
            this.x = lerpAngle(this.x, this.xTarget, 0.1);
            this.y = lerpAngle(this.y, this.yTarget, 0.1);

            const drag = (inputManager.isDragging() || isShiftPressed) ? 0.92 : 0.96;

            this.txVel *= drag;
            this.tyVel *= drag;

            const kSpringZ = 0.1;
            this.z += zTargetDelta * kSpringZ;

            getMatrixAxisX(scratchVec3a, this.camera.worldMatrix);
            vec3.scaleAndAdd(this.translation, this.translation, scratchVec3a, this.txVel * this.z * this.sceneMoveSpeedMult);

            getMatrixAxisY(scratchVec3a, this.camera.worldMatrix);
            vec3.scaleAndAdd(this.translation, this.translation, scratchVec3a, this.tyVel * this.z * this.sceneMoveSpeedMult);

            this.forceUpdate = false;
        }

        const eyePos = scratchVec3a;

        calcUnitSphericalCoordinates(eyePos, this.x, this.y);
        vec3.scale(eyePos, eyePos, -this.farPlane / 2);
        vec3.add(eyePos, eyePos, this.translation);
        mat4.targetTo(this.camera.worldMatrix, eyePos, this.translation, Vec3UnitY);
        this.camera.setOrthographic(-this.z * 10 * this.sceneMoveSpeedMult, this.camera.aspect, this.nearPlane, this.farPlane);
        this.camera.worldMatrixUpdated();

        return updated ? CameraUpdateResult.Changed : CameraUpdateResult.Unchanged;
    }
}

function texProjCamera(dst: mat4, clipFromViewMatrix: ReadonlyMat4, scaleS: number, scaleT: number, transS: number, transT: number): void {
    const projMtx = clipFromViewMatrix;

    // Avoid multiplications where we know the result will be 0.
    dst[0]  = projMtx[0]  * scaleS;
    dst[4]  = 0.0;
    dst[8]  = projMtx[8]  * scaleS + projMtx[11] * transS;
    dst[12] = projMtx[12] * scaleS + projMtx[15] * transS;

    dst[1]  = 0.0;
    dst[5]  = projMtx[5]  * scaleT;
    dst[9]  = projMtx[9]  * scaleT + projMtx[11] * transT;
    dst[13] = projMtx[12] * scaleT + projMtx[15] * transT;

    // Move from third column.
    dst[2]  = 0.0;
    dst[6]  = 0.0;
    dst[10] = projMtx[11];
    dst[14] = projMtx[15];

    // Fill with junk to try and signal when something has gone horribly wrong. This should go unused,
    // since this is supposed to generate a mat4x3 matrix.
    dst[3]  = 9999.0;
    dst[7]  = 9999.0;
    dst[11] = 9999.0;
    dst[15] = 9999.0;
}

export function texProjCameraSceneTex(dst: mat4, clipFromViewMatrix: ReadonlyMat4, flipYScale: number): void {
    // Map from -1 to 1 to 0 to 1.
    let scaleS = 0.5, scaleT = -0.5 * flipYScale, transS = 0.5, transT = 0.5;
    texProjCamera(dst, clipFromViewMatrix, scaleS, scaleT, transS, transT);
}
