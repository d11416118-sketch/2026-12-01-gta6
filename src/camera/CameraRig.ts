import * as THREE from 'three';
import { CollisionGroups, Vec3 } from '../types';
import { PhysicsWorld } from '../core/PhysicsWorld';

export type CameraMode = 'walking' | 'aiming' | 'driving';

export interface CameraTargetState {
  position: Vec3;
  mode: CameraMode;
  vehicleSpeedKmh?: number;
  vehicleYaw?: number;
  instantSnap?: boolean;
}

export interface CameraRigOptions {
  camera: THREE.PerspectiveCamera;
  physics: PhysicsWorld;
  domElement?: HTMLElement;
  initialYaw?: number;
  initialPitch?: number;
  yawSensitivity?: number;
  pitchSensitivity?: number;
}

interface ModeProfile {
  distance: number;
  fov: number;
  shoulderOffset: number;
  targetHeight: number;
}

function normalizeAngle(angle: number): number {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

const MIN_PITCH = -1.05;
const MAX_PITCH = 0.72;

export class CameraRig {
  readonly camera: THREE.PerspectiveCamera;
  private readonly physics: PhysicsWorld;

  private yaw: number;
  private pitch: number;
  private readonly yawSensitivity: number;
  private readonly pitchSensitivity: number;

  private readonly smoothedTarget = new THREE.Vector3();
  private initializedTarget = false;

  private currentDistance = 4.6;
  private effectiveDistance = 4.6;
  private currentFov = 60;
  private currentShoulderOffset = 0.26;
  private currentTargetHeight = 1.48;

  private shakeTrauma = 0;
  private shakeTime = 0;
  private recoilPitch = 0;
  private recoilYaw = 0;
  private timeSinceMouseMove = 5;

  private domElement: HTMLElement | null = null;
  private inputAttached = false;
  private inputEnabled = true;
  private isDragging = false;
  private lastPointerX = 0;
  private lastPointerY = 0;

  private readonly tmpLookDir = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpPivot = new THREE.Vector3();
  private readonly tmpBasePivot = new THREE.Vector3();
  private readonly tmpBackDir = new THREE.Vector3();
  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpLookAt = new THREE.Vector3();

  constructor(options: CameraRigOptions) {
    this.camera = options.camera;
    this.physics = options.physics;
    this.yaw = options.initialYaw ?? Math.PI;
    this.pitch = THREE.MathUtils.clamp(options.initialPitch ?? -0.18, MIN_PITCH, MAX_PITCH);
    this.yawSensitivity = options.yawSensitivity ?? 0.0024;
    this.pitchSensitivity = options.pitchSensitivity ?? 0.0020;

    if (options.domElement) {
      this.attachInput(options.domElement);
    }
  }

  private readonly onMouseDown = (e: MouseEvent): void => {
    if (!this.inputEnabled) return;
    if (e.button === 0 || e.button === 1 || e.button === 2) {
      this.isDragging = true;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
    }
  };

  private readonly onMouseUp = (): void => {
    this.isDragging = false;
  };

  private readonly onMouseMove = (e: MouseEvent): void => {
    if (!this.inputEnabled) return;

    const locked =
      typeof document !== 'undefined' &&
      this.domElement !== null &&
      document.pointerLockElement === this.domElement;

    if (locked) {
      this.addLookDelta(e.movementX, e.movementY);
      return;
    }

    if (this.isDragging) {
      const dx = e.movementX !== 0 ? e.movementX : e.clientX - this.lastPointerX;
      const dy = e.movementY !== 0 ? e.movementY : e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      this.addLookDelta(dx, dy);
    }
  };

  private readonly onContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
  };

  private readonly onBlur = (): void => {
    this.isDragging = false;
  };

  attachInput(domElement: HTMLElement): void {
    if (this.inputAttached) return;
    this.domElement = domElement;
    domElement.addEventListener('mousedown', this.onMouseDown);
    domElement.addEventListener('contextmenu', this.onContextMenu);
    if (typeof window !== 'undefined') {
      window.addEventListener('mousemove', this.onMouseMove);
      window.addEventListener('mouseup', this.onMouseUp);
      window.addEventListener('blur', this.onBlur);
    }
    this.inputAttached = true;
  }

  setInputEnabled(enabled: boolean): void {
    this.inputEnabled = enabled;
    if (!enabled) {
      this.isDragging = false;
    }
  }

  requestPointerLock(): void {
    if (!this.domElement || typeof document === 'undefined') return;
    if (document.pointerLockElement === this.domElement) return;
    try {
      const maybePromise = this.domElement.requestPointerLock?.() as unknown as Promise<void> | undefined;
      if (maybePromise && typeof maybePromise.catch === 'function') {
        maybePromise.catch(() => {});
      }
    } catch {
      // Graceful fallback: drag-to-look continues working without pointer lock
    }
  }

  isPointerLocked(): boolean {
    if (typeof document === 'undefined' || !this.domElement) return false;
    return document.pointerLockElement === this.domElement;
  }

  addLookDelta(dx: number, dy: number): void {
    if (dx === 0 && dy === 0) return;
    // Clamp absurd spikes when pointer lock engages/disengages
    const clampedDx = THREE.MathUtils.clamp(dx, -200, 200);
    const clampedDy = THREE.MathUtils.clamp(dy, -200, 200);

    // Moving mouse right (dx > 0) turns right (-yaw per src/types.ts convention)
    this.yaw = normalizeAngle(this.yaw - clampedDx * this.yawSensitivity);
    this.pitch = THREE.MathUtils.clamp(
      this.pitch - clampedDy * this.pitchSensitivity,
      MIN_PITCH,
      MAX_PITCH,
    );
    this.timeSinceMouseMove = 0;
  }

  setYawPitch(yaw: number, pitch?: number): void {
    this.yaw = normalizeAngle(yaw);
    if (pitch !== undefined) {
      this.pitch = THREE.MathUtils.clamp(pitch, MIN_PITCH, MAX_PITCH);
    }
  }

  addShake(amount: number): void {
    this.shakeTrauma = THREE.MathUtils.clamp(this.shakeTrauma + amount, 0, 1);
  }

  addExplosionShake(origin: Vec3, maxDist = 48, intensity = 0.85): void {
    const dx = this.camera.position.x - origin.x;
    const dy = this.camera.position.y - origin.y;
    const dz = this.camera.position.z - origin.z;
    const dist = Math.hypot(dx, dy, dz);
    if (dist >= maxDist) return;
    const falloff = 1 - dist / maxDist;
    this.addShake(intensity * falloff * falloff);
  }

  addRecoilKick(kick: number): void {
    if (kick <= 0) return;
    this.recoilPitch = THREE.MathUtils.clamp(this.recoilPitch + kick * 0.85, -0.25, 0.28);
    this.recoilYaw = THREE.MathUtils.clamp(
      this.recoilYaw + (Math.random() - 0.5) * kick * 0.45,
      -0.12,
      0.12,
    );
    this.pitch = THREE.MathUtils.clamp(this.pitch + kick * 0.22, MIN_PITCH, MAX_PITCH);
    this.addShake(Math.min(0.24, kick * 3.8));
  }

  private getModeProfile(mode: CameraMode, vehicleSpeedKmh: number): ModeProfile {
    if (mode === 'aiming') {
      return {
        distance: 2.15,
        fov: 45,
        shoulderOffset: 0.62,
        targetHeight: 1.52,
      };
    }
    if (mode === 'driving') {
      const speedRatio = THREE.MathUtils.clamp(Math.abs(vehicleSpeedKmh) / 110, 0, 1);
      return {
        distance: 6.3 + speedRatio * 1.5,
        fov: 62 + speedRatio * 16,
        shoulderOffset: 0.0,
        targetHeight: 1.65,
      };
    }
    return {
      distance: 4.6,
      fov: 60,
      shoulderOffset: 0.26,
      targetHeight: 1.48,
    };
  }

  update(dt: number, target: CameraTargetState): void {
    const safeDt = Math.min(Math.max(dt, 0), 0.05);
    this.timeSinceMouseMove += safeDt;
    this.shakeTime += safeDt;

    // 1. Target position smoothing
    if (!this.initializedTarget || target.instantSnap) {
      this.smoothedTarget.set(target.position.x, target.position.y, target.position.z);
      this.initializedTarget = true;
    } else {
      const horizRate = target.mode === 'driving' ? 16 : 24;
      const vertRate = target.mode === 'driving' ? 12 : 18;
      const hBlend = 1 - Math.exp(-horizRate * safeDt);
      const vBlend = 1 - Math.exp(-vertRate * safeDt);
      this.smoothedTarget.x += (target.position.x - this.smoothedTarget.x) * hBlend;
      this.smoothedTarget.y += (target.position.y - this.smoothedTarget.y) * vBlend;
      this.smoothedTarget.z += (target.position.z - this.smoothedTarget.z) * hBlend;
    }

    // 2. Dynamic chase yaw alignment when driving without recent manual mouse orbit
    const vehicleSpeed = target.vehicleSpeedKmh ?? 0;
    if (
      target.mode === 'driving' &&
      target.vehicleYaw !== undefined &&
      Math.abs(vehicleSpeed) > 6 &&
      this.timeSinceMouseMove > 1.1
    ) {
      const diff = normalizeAngle(target.vehicleYaw - this.yaw);
      const alignBlend = 1 - Math.exp(-2.8 * safeDt);
      this.yaw = normalizeAngle(this.yaw + diff * alignBlend);
    }

    // 3. Smooth mode parameter blending
    const profile = this.getModeProfile(target.mode, vehicleSpeed);
    const paramRate = target.mode === 'aiming' ? 14 : 9;
    const paramBlend = target.instantSnap ? 1 : 1 - Math.exp(-paramRate * safeDt);

    this.currentDistance += (profile.distance - this.currentDistance) * paramBlend;
    this.currentFov += (profile.fov - this.currentFov) * paramBlend;
    this.currentShoulderOffset += (profile.shoulderOffset - this.currentShoulderOffset) * paramBlend;
    this.currentTargetHeight += (profile.targetHeight - this.currentTargetHeight) * paramBlend;

    if (Math.abs(this.camera.fov - this.currentFov) > 0.03) {
      this.camera.fov = this.currentFov;
      this.camera.updateProjectionMatrix();
    }

    // 4. Decay recoil & shake
    const recoilDecay = Math.exp(-11 * safeDt);
    this.recoilPitch *= recoilDecay;
    this.recoilYaw *= recoilDecay;
    this.shakeTrauma = Math.max(0, this.shakeTrauma - safeDt * 1.9);

    // 5. Compute camera basis vectors
    const effYaw = this.yaw + this.recoilYaw;
    const effPitch = THREE.MathUtils.clamp(this.pitch + this.recoilPitch, -1.12, 0.78);
    const cosP = Math.cos(effPitch);

    this.tmpLookDir.set(
      Math.sin(effYaw) * cosP,
      Math.sin(effPitch),
      Math.cos(effYaw) * cosP,
    ).normalize();

    this.tmpRight.set(-Math.cos(effYaw), 0, Math.sin(effYaw)).normalize();

    // 6. Anti-clipping check for shoulder offset
    this.tmpBasePivot.set(
      this.smoothedTarget.x,
      this.smoothedTarget.y + this.currentTargetHeight,
      this.smoothedTarget.z,
    );

    let safeShoulder = this.currentShoulderOffset;
    if (safeShoulder > 0.02) {
      const shoulderHit = this.physics.raycast(
        { x: this.tmpBasePivot.x, y: this.tmpBasePivot.y, z: this.tmpBasePivot.z },
        { x: this.tmpRight.x, y: 0, z: this.tmpRight.z },
        safeShoulder + 0.26,
        { collisionGroups: CollisionGroups.CAMERA_RAY, solid: true },
      );
      if (shoulderHit) {
        safeShoulder = Math.max(0, shoulderHit.distance - 0.24);
      }
    }

    this.tmpPivot.copy(this.tmpBasePivot).addScaledVector(this.tmpRight, safeShoulder);

    // 7. Raycast anti-clipping from pivot backwards along spring arm against world buildings/ground
    this.tmpBackDir.copy(this.tmpLookDir).negate();
    const armHit = this.physics.raycast(
      { x: this.tmpPivot.x, y: this.tmpPivot.y, z: this.tmpPivot.z },
      { x: this.tmpBackDir.x, y: this.tmpBackDir.y, z: this.tmpBackDir.z },
      this.currentDistance + 0.32,
      { collisionGroups: CollisionGroups.CAMERA_RAY, solid: true },
    );

    const targetSafeDist = armHit
      ? Math.max(0.45, armHit.distance - 0.26)
      : this.currentDistance;

    if (target.instantSnap) {
      this.effectiveDistance = targetSafeDist;
    } else {
      const pullRate = targetSafeDist < this.effectiveDistance ? 28 : 8.5;
      const pullBlend = 1 - Math.exp(-pullRate * safeDt);
      this.effectiveDistance += (targetSafeDist - this.effectiveDistance) * pullBlend;
    }

    this.tmpCamPos.copy(this.tmpPivot).addScaledVector(this.tmpBackDir, this.effectiveDistance);

    // Keep camera above ground surface as an extra safety guard
    if (this.tmpCamPos.y < 0.35) {
      this.tmpCamPos.y = 0.35;
    }

    // 8. Apply subtle procedural shake
    const shakeMag = this.shakeTrauma * this.shakeTrauma;
    if (shakeMag > 0.0005) {
      const t = this.shakeTime * 38;
      const sx = Math.sin(t * 1.13) * 0.14 * shakeMag;
      const sy = Math.cos(t * 1.47) * 0.14 * shakeMag;
      this.tmpCamPos.addScaledVector(this.tmpRight, sx);
      this.tmpCamPos.y += sy;
    }

    this.camera.position.copy(this.tmpCamPos);
    this.tmpLookAt.copy(this.tmpPivot).addScaledVector(this.tmpLookDir, 25);
    this.camera.lookAt(this.tmpLookAt);

    if (shakeMag > 0.0005) {
      this.camera.rotateZ(Math.sin(this.shakeTime * 44) * 0.025 * shakeMag);
    }
  }

  getYaw(): number {
    return this.yaw;
  }

  getPitch(): number {
    return this.pitch;
  }

  getForwardDirection(target = new THREE.Vector3()): THREE.Vector3 {
    this.camera.getWorldDirection(target);
    return target;
  }

  getPosition(target = new THREE.Vector3()): THREE.Vector3 {
    return target.copy(this.camera.position);
  }

  getAimRay(): { origin: Vec3; direction: Vec3 } {
    this.camera.getWorldDirection(this.tmpLookDir);
    return {
      origin: {
        x: this.camera.position.x,
        y: this.camera.position.y,
        z: this.camera.position.z,
      },
      direction: {
        x: this.tmpLookDir.x,
        y: this.tmpLookDir.y,
        z: this.tmpLookDir.z,
      },
    };
  }

  resize(aspect: number): void {
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
  }

  dispose(): void {
    if (this.inputAttached && this.domElement) {
      this.domElement.removeEventListener('mousedown', this.onMouseDown);
      this.domElement.removeEventListener('contextmenu', this.onContextMenu);
      if (typeof window !== 'undefined') {
        window.removeEventListener('mousemove', this.onMouseMove);
        window.removeEventListener('mouseup', this.onMouseUp);
        window.removeEventListener('blur', this.onBlur);
      }
      this.inputAttached = false;
    }
  }
}
