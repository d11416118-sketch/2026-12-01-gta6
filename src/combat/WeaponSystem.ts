import * as THREE from 'three';
import {
  CollisionGroups,
  EntityType,
  SubsystemCallbacks,
  Vec3,
  WEAPON_ORDER,
  WEAPON_SPECS,
  WeaponHitEvent,
  WeaponId,
  WeaponSpec,
  WeaponState,
} from '../types';
import { PhysicsWorld, RAPIER } from '../core/PhysicsWorld';

export interface WeaponSystemOptions {
  scene: THREE.Scene;
  physics: PhysicsWorld;
  callbacks?: SubsystemCallbacks;
  domElement?: HTMLElement;
  applyImpulseToDynamicBodies?: boolean;
  onWeaponSwitch?: (weaponId: WeaponId) => void;
  onReloadStart?: (weaponId: WeaponId, durationSec: number) => void;
  onRecoil?: (weaponId: WeaponId, recoilKick: number) => void;
}

export interface WeaponUpdateContext {
  cameraOrigin: Vec3;
  cameraDirection: Vec3;
  muzzleOrigin: Vec3;
  meleeOrigin?: Vec3;
  inVehicle?: boolean;
  enabled?: boolean;
  excludeCollider?: RAPIER.Collider;
  excludeEntityIds?: readonly string[];
}

interface ActiveTracer {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  age: number;
  maxAge: number;
}

interface ActiveSpark {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  velocity: THREE.Vector3;
  age: number;
  maxAge: number;
  gravity: number;
}

interface ActiveImpactFlash {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  age: number;
  maxAge: number;
}

const DEFAULT_AMMO_MAG: Record<WeaponId, number> = {
  fists: 0,
  pistol: WEAPON_SPECS.pistol.magSize,
  smg: WEAPON_SPECS.smg.magSize,
  shotgun: WEAPON_SPECS.shotgun.magSize,
};

const DEFAULT_AMMO_RESERVE: Record<WeaponId, number> = {
  fists: 0,
  pistol: 60,
  smg: 120,
  shotgun: 32,
};

export class WeaponSystem {
  private readonly scene: THREE.Scene;
  private readonly physics: PhysicsWorld;
  private readonly callbacks?: SubsystemCallbacks;
  private readonly applyImpulseToDynamicBodies: boolean;
  private readonly onWeaponSwitchCb?: (weaponId: WeaponId) => void;
  private readonly onReloadStartCb?: (weaponId: WeaponId, durationSec: number) => void;
  private readonly onRecoilCb?: (weaponId: WeaponId, recoilKick: number) => void;

  private activeWeapon: WeaponId = 'pistol';
  private ammoInMag: Record<WeaponId, number> = { ...DEFAULT_AMMO_MAG };
  private ammoReserve: Record<WeaponId, number> = { ...DEFAULT_AMMO_RESERVE };

  private cooldownTimer = 0;
  private isReloading = false;
  private reloadTimer = 0;
  private reloadDuration = 0;
  private aiming = false;
  private triggerHeld = false;
  private pendingSemiShot = false;
  private enabled = true;
  private bloomRad = 0;
  private accumulatedRecoilKick = 0;
  private lastFiredEvent: { weaponId: WeaponId; kick: number } | null = null;

  private domElement: HTMLElement | null = null;
  private inputAttached = false;

  // Pooled / managed visual FX
  private readonly tracerGeo = new THREE.CylinderGeometry(0.016, 0.016, 1, 6, 1, true);
  private readonly sparkGeo = new THREE.BoxGeometry(0.055, 0.055, 0.14);
  private readonly impactFlashGeo = new THREE.SphereGeometry(0.11, 8, 6);
  private readonly muzzlePlaneGeo = new THREE.PlaneGeometry(0.28, 0.14);
  private readonly tracers: ActiveTracer[] = [];
  private readonly sparks: ActiveSpark[] = [];
  private readonly impactFlashes: ActiveImpactFlash[] = [];

  private readonly muzzleGroup = new THREE.Group();
  private readonly muzzleMat = new THREE.MeshBasicMaterial({
    color: 0xffe07d,
    transparent: true,
    opacity: 0.95,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  private readonly muzzleLight = new THREE.PointLight(0xffb84d, 0, 8, 2);
  private muzzleFlashAge = 1;
  private readonly muzzleFlashDuration = 0.055;

  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpVecC = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly upAxis = new THREE.Vector3(0, 1, 0);

  constructor(options: WeaponSystemOptions) {
    this.scene = options.scene;
    this.physics = options.physics;
    this.callbacks = options.callbacks;
    this.applyImpulseToDynamicBodies = options.applyImpulseToDynamicBodies ?? false;
    this.onWeaponSwitchCb = options.onWeaponSwitch;
    this.onReloadStartCb = options.onReloadStart;
    this.onRecoilCb = options.onRecoil;

    this.buildMuzzleFlashRig();

    if (options.domElement) {
      this.attachInput(options.domElement);
    }
  }

  private buildMuzzleFlashRig(): void {
    const finA = new THREE.Mesh(this.muzzlePlaneGeo, this.muzzleMat);
    const finB = new THREE.Mesh(this.muzzlePlaneGeo, this.muzzleMat);
    finB.rotation.z = Math.PI / 2;
    const finC = new THREE.Mesh(this.muzzlePlaneGeo, this.muzzleMat);
    finC.rotation.y = Math.PI / 2;

    this.muzzleGroup.add(finA, finB, finC);
    this.muzzleGroup.visible = false;
    this.scene.add(this.muzzleGroup);
    this.scene.add(this.muzzleLight);
  }

  private readonly onMouseDown = (e: MouseEvent): void => {
    if (!this.enabled) return;
    if (e.button === 0) {
      this.triggerHeld = true;
      this.pendingSemiShot = true;
    } else if (e.button === 2) {
      this.aiming = true;
    }
  };

  private readonly onMouseUp = (e: MouseEvent): void => {
    if (e.button === 0) {
      this.triggerHeld = false;
    } else if (e.button === 2) {
      this.aiming = false;
    }
  };

  private readonly onContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
  };

  private readonly onWheel = (e: WheelEvent): void => {
    if (!this.enabled) return;
    if (Math.abs(e.deltaY) < 1) return;
    this.cycleWeapon(e.deltaY > 0 ? 1 : -1);
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    if (!this.enabled) return;
    if (e.code === 'Digit1') this.switchWeapon('fists');
    else if (e.code === 'Digit2') this.switchWeapon('pistol');
    else if (e.code === 'Digit3') this.switchWeapon('smg');
    else if (e.code === 'Digit4') this.switchWeapon('shotgun');
    else if (e.code === 'KeyR') this.reload();
  };

  private readonly onBlur = (): void => {
    this.triggerHeld = false;
    this.pendingSemiShot = false;
    this.aiming = false;
  };

  attachInput(domElement: HTMLElement): void {
    if (this.inputAttached) return;
    this.domElement = domElement;
    domElement.addEventListener('mousedown', this.onMouseDown);
    domElement.addEventListener('contextmenu', this.onContextMenu);
    domElement.addEventListener('wheel', this.onWheel, { passive: true });
    if (typeof window !== 'undefined') {
      window.addEventListener('mouseup', this.onMouseUp);
      window.addEventListener('keydown', this.onKeyDown);
      window.addEventListener('blur', this.onBlur);
    }
    this.inputAttached = true;
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (!enabled) {
      this.triggerHeld = false;
      this.pendingSemiShot = false;
      this.aiming = false;
    }
  }

  setAiming(aiming: boolean): void {
    this.aiming = aiming;
  }

  isAiming(): boolean {
    return this.aiming && this.enabled;
  }

  setTriggerHeld(held: boolean): void {
    if (held && !this.triggerHeld) {
      this.pendingSemiShot = true;
    }
    this.triggerHeld = held;
  }

  switchWeapon(weaponId: WeaponId): boolean {
    if (this.activeWeapon === weaponId) return false;
    this.activeWeapon = weaponId;
    this.isReloading = false;
    this.reloadTimer = 0;
    this.reloadDuration = 0;
    this.cooldownTimer = Math.min(this.cooldownTimer, 0.12);
    this.bloomRad = 0;
    this.onWeaponSwitchCb?.(weaponId);
    return true;
  }

  cycleWeapon(delta: 1 | -1): WeaponId {
    const idx = WEAPON_ORDER.indexOf(this.activeWeapon);
    const nextIdx = (idx + delta + WEAPON_ORDER.length) % WEAPON_ORDER.length;
    const next = WEAPON_ORDER[nextIdx];
    this.switchWeapon(next);
    return next;
  }

  reload(): boolean {
    const spec = WEAPON_SPECS[this.activeWeapon];
    if (spec.magSize <= 0 || this.isReloading) return false;
    const inMag = this.ammoInMag[this.activeWeapon];
    const reserve = this.ammoReserve[this.activeWeapon];
    if (inMag >= spec.magSize || reserve <= 0) return false;

    this.isReloading = true;
    this.reloadDuration = spec.reloadTime;
    this.reloadTimer = spec.reloadTime;
    this.callbacks?.onWeaponReload?.(this.activeWeapon);
    this.onReloadStartCb?.(this.activeWeapon, spec.reloadTime);
    return true;
  }

  addAmmo(weaponId: WeaponId, amount: number): number {
    if (amount <= 0) return 0;
    const spec = WEAPON_SPECS[weaponId];
    if (spec.reserveMax <= 0) return 0;
    const prev = this.ammoReserve[weaponId];
    this.ammoReserve[weaponId] = Math.min(spec.reserveMax, prev + amount);
    return this.ammoReserve[weaponId] - prev;
  }

  update(dt: number, context: WeaponUpdateContext): WeaponHitEvent[] {
    const safeDt = Math.min(Math.max(dt, 0), 0.05);

    this.updateVisualFX(safeDt);
    this.cooldownTimer = Math.max(0, this.cooldownTimer - safeDt);
    this.bloomRad = Math.max(0, this.bloomRad * Math.exp(-9 * safeDt) - 0.002 * safeDt);

    const canOperate = (context.enabled ?? this.enabled) && !context.inVehicle;
    if (!canOperate) {
      this.pendingSemiShot = false;
      if (context.inVehicle) {
        this.aiming = false;
      }
      return [];
    }

    if (this.isReloading) {
      this.reloadTimer -= safeDt;
      if (this.reloadTimer <= 0) {
        this.finishReload();
      }
      this.pendingSemiShot = false;
      return [];
    }

    const spec = WEAPON_SPECS[this.activeWeapon];
    const wantsFire = spec.automatic ? this.triggerHeld : this.pendingSemiShot;
    this.pendingSemiShot = false;

    if (wantsFire && this.cooldownTimer <= 0) {
      return this.executeFire(context);
    }

    return [];
  }

  private finishReload(): void {
    const spec = WEAPON_SPECS[this.activeWeapon];
    const needed = Math.max(0, spec.magSize - this.ammoInMag[this.activeWeapon]);
    const available = this.ammoReserve[this.activeWeapon];
    const loaded = Math.min(needed, available);

    this.ammoInMag[this.activeWeapon] += loaded;
    this.ammoReserve[this.activeWeapon] -= loaded;
    this.isReloading = false;
    this.reloadTimer = 0;
    this.reloadDuration = 0;
  }

  /**
   * Executes one trigger pull (melee punch, single bullet, or shotgun blast).
   */
  executeFire(context: WeaponUpdateContext): WeaponHitEvent[] {
    const weaponId = this.activeWeapon;
    const spec = WEAPON_SPECS[weaponId];

    // Check magazine for firearms
    if (spec.magSize > 0) {
      if (this.ammoInMag[weaponId] <= 0) {
        this.cooldownTimer = 0.25;
        if (this.ammoReserve[weaponId] > 0) {
          this.reload();
        } else {
          this.callbacks?.onWeaponEmpty?.(weaponId);
        }
        return [];
      }
      this.ammoInMag[weaponId] -= 1;
    }

    this.cooldownTimer = 1 / spec.fireRate;
    this.accumulatedRecoilKick += spec.recoilKick;
    this.lastFiredEvent = { weaponId, kick: spec.recoilKick };
    this.onRecoilCb?.(weaponId, spec.recoilKick);

    const origin = weaponId === 'fists' ? (context.meleeOrigin ?? context.muzzleOrigin) : context.muzzleOrigin;
    this.callbacks?.onWeaponFire?.(weaponId, 'player', origin);

    if (weaponId === 'fists') {
      return this.fireMelee(context, spec);
    }

    return this.fireBallistic(context, spec);
  }

  private fireMelee(context: WeaponUpdateContext, spec: WeaponSpec): WeaponHitEvent[] {
    const origin = context.meleeOrigin ?? context.muzzleOrigin;
    const camDir = this.tmpVecA
      .set(context.cameraDirection.x, context.cameraDirection.y, context.cameraDirection.z)
      .normalize();

    const excludeIds = context.excludeEntityIds ?? ['player'];
    const rayOptions = {
      collisionGroups: CollisionGroups.PLAYER_WEAPON_RAY,
      excludeCollider: context.excludeCollider,
      excludeEntityIds: excludeIds,
      solid: true,
    };

    // Fan slight angles (center, left, right, low) so melee punches hit NPCs and low props reliably
    const offsets = [
      { yaw: 0, pitch: 0 },
      { yaw: -0.22, pitch: 0 },
      { yaw: 0.22, pitch: 0 },
      { yaw: 0, pitch: -0.22 },
    ];
    let bestHit: ReturnType<PhysicsWorld['raycast']> = null;
    let bestDir = { x: camDir.x, y: camDir.y, z: camDir.z };

    for (const off of offsets) {
      const cos = Math.cos(off.yaw);
      const sin = Math.sin(off.yaw);
      const dir = {
        x: camDir.x * cos - camDir.z * sin,
        y: camDir.y + off.pitch,
        z: camDir.x * sin + camDir.z * cos,
      };
      const hit = this.physics.raycast(origin, dir, spec.range, rayOptions);
      if (hit && (!bestHit || hit.distance < bestHit.distance)) {
        bestHit = hit;
        bestDir = dir;
      }
    }

    if (!bestHit) {
      return [];
    }

    const hitEvent = this.buildHitEvent(
      'fists',
      bestDir,
      spec.damage,
      spec.impulse,
      bestHit,
    );
    this.spawnImpactEffect(hitEvent.point, hitEvent.normal, hitEvent.targetType);
    this.maybeApplyBodyImpulse(bestHit.collider, hitEvent.point, bestDir, spec.impulse);
    this.callbacks?.onWeaponHit?.(hitEvent);
    return [hitEvent];
  }

  private fireBallistic(context: WeaponUpdateContext, spec: WeaponSpec): WeaponHitEvent[] {
    const muzzle = context.muzzleOrigin;
    const camOrigin = context.cameraOrigin;
    const camDir = this.tmpVecA
      .set(context.cameraDirection.x, context.cameraDirection.y, context.cameraDirection.z)
      .normalize();

    const excludeIds = context.excludeEntityIds ?? ['player'];
    const rayOptions = {
      collisionGroups: CollisionGroups.PLAYER_WEAPON_RAY,
      excludeCollider: context.excludeCollider,
      excludeEntityIds: excludeIds,
      solid: true,
    };

    // 1. Find exact crosshair target point via camera center ray
    const camToMuzzleDist = Math.hypot(
      muzzle.x - camOrigin.x,
      muzzle.y - camOrigin.y,
      muzzle.z - camOrigin.z,
    );
    const camHit = this.physics.raycast(
      camOrigin,
      { x: camDir.x, y: camDir.y, z: camDir.z },
      spec.range + camToMuzzleDist,
      rayOptions,
    );

    const targetPoint = this.tmpVecB;
    if (camHit && camHit.distance > camToMuzzleDist + 0.4) {
      targetPoint.set(camHit.point.x, camHit.point.y, camHit.point.z);
    } else {
      targetPoint.set(
        camOrigin.x + camDir.x * (spec.range + camToMuzzleDist),
        camOrigin.y + camDir.y * (spec.range + camToMuzzleDist),
        camOrigin.z + camDir.z * (spec.range + camToMuzzleDist),
      );
    }

    // Base aim direction from muzzle to crosshair target
    const aimDir = this.tmpVecC.copy(targetPoint).sub(this.tmpVecA.set(muzzle.x, muzzle.y, muzzle.z));
    if (aimDir.lengthSq() < 0.05 || aimDir.dot(camDir) <= 0) {
      aimDir.copy(camDir);
    } else {
      aimDir.normalize();
    }

    // Spawn bright muzzle flash at muzzle
    this.triggerMuzzleFlash(muzzle, aimDir, spec.id);

    const baseSpread = (this.aiming ? spec.otsSpreadRad : spec.spreadRad) + this.bloomRad;
    this.bloomRad = Math.min(0.08, this.bloomRad + spec.recoilKick * 0.65);

    const hits: WeaponHitEvent[] = [];

    // Orthonormal basis perpendicular to aimDir for spread cone
    const perpA = new THREE.Vector3();
    if (Math.abs(aimDir.y) < 0.92) {
      perpA.crossVectors(aimDir, this.upAxis).normalize();
    } else {
      perpA.set(1, 0, 0).cross(aimDir).normalize();
    }
    const perpB = new THREE.Vector3().crossVectors(aimDir, perpA).normalize();

    for (let p = 0; p < spec.pellets; p++) {
      const r = Math.sqrt(Math.random()) * baseSpread;
      const theta = Math.random() * Math.PI * 2;
      const pelletDir = new THREE.Vector3()
        .copy(aimDir)
        .addScaledVector(perpA, Math.cos(theta) * r)
        .addScaledVector(perpB, Math.sin(theta) * r)
        .normalize();

      const dirVec3: Vec3 = { x: pelletDir.x, y: pelletDir.y, z: pelletDir.z };
      const hit = this.physics.raycast(muzzle, dirVec3, spec.range, rayOptions);

      const endPoint: Vec3 = hit
        ? hit.point
        : {
            x: muzzle.x + dirVec3.x * spec.range,
            y: muzzle.y + dirVec3.y * spec.range,
            z: muzzle.z + dirVec3.z * spec.range,
          };

      this.spawnTracer(muzzle, endPoint, spec.id === 'shotgun' ? 0xffbb55 : 0xffe47a);

      if (hit) {
        const hitEvent = this.buildHitEvent(
          spec.id,
          dirVec3,
          spec.damage,
          spec.impulse,
          hit,
        );
        this.spawnImpactEffect(hitEvent.point, hitEvent.normal, hitEvent.targetType);
        this.maybeApplyBodyImpulse(hit.collider, hitEvent.point, dirVec3, spec.impulse);
        this.callbacks?.onWeaponHit?.(hitEvent);
        hits.push(hitEvent);
      }
    }

    return hits;
  }

  private buildHitEvent(
    weaponId: WeaponId,
    direction: Vec3,
    damage: number,
    impulse: number,
    hit: NonNullable<ReturnType<PhysicsWorld['raycast']>>,
  ): WeaponHitEvent {
    const targetType: EntityType | 'none' = hit.entity?.entityType ?? 'world';
    const targetId = hit.entity?.entityId ?? `collider_${hit.colliderHandle}`;
    return {
      weaponId,
      shooterType: 'player',
      shooterId: 'player',
      targetType,
      targetId,
      point: hit.point,
      normal: hit.normal,
      direction,
      damage,
      impulse,
      distance: hit.distance,
    };
  }

  private maybeApplyBodyImpulse(
    collider: RAPIER.Collider,
    point: Vec3,
    dir: Vec3,
    impulseMag: number,
  ): void {
    if (!this.applyImpulseToDynamicBodies) return;
    const body = collider.parent();
    if (!body || !body.isDynamic()) return;
    body.applyImpulseAtPoint(
      {
        x: dir.x * impulseMag,
        y: (dir.y + 0.15) * impulseMag,
        z: dir.z * impulseMag,
      },
      point,
      true,
    );
  }

  private triggerMuzzleFlash(origin: Vec3, dir: THREE.Vector3, weaponId: WeaponId): void {
    this.muzzleFlashAge = 0;
    this.muzzleGroup.position.set(origin.x, origin.y, origin.z);
    const scale = weaponId === 'shotgun' ? 1.45 : weaponId === 'smg' ? 0.95 : 1.05;
    this.muzzleGroup.scale.setScalar(scale);

    this.tmpVecA.set(origin.x + dir.x, origin.y + dir.y, origin.z + dir.z);
    this.muzzleGroup.lookAt(this.tmpVecA);
    this.muzzleGroup.rotateZ(Math.random() * Math.PI);
    this.muzzleGroup.visible = true;
    this.muzzleMat.opacity = 0.95;

    this.muzzleLight.position.set(origin.x, origin.y + 0.05, origin.z);
    this.muzzleLight.intensity = weaponId === 'shotgun' ? 5.5 : 3.6;
  }

  spawnTracer(from: Vec3, to: Vec3, color = 0xffe47a): void {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const dz = to.z - from.z;
    const dist = Math.hypot(dx, dy, dz);
    if (dist < 0.08) return;

    const material = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(this.tracerGeo, material);
    mesh.position.set((from.x + to.x) * 0.5, (from.y + to.y) * 0.5, (from.z + to.z) * 0.5);

    this.tmpVecA.set(dx / dist, dy / dist, dz / dist);
    this.tmpQuat.setFromUnitVectors(this.upAxis, this.tmpVecA);
    mesh.quaternion.copy(this.tmpQuat);
    mesh.scale.set(1, dist, 1);

    this.scene.add(mesh);
    this.tracers.push({
      mesh,
      material,
      age: 0,
      maxAge: 0.085,
    });
  }

  spawnImpactEffect(point: Vec3, normal: Vec3, targetType: EntityType | 'none'): void {
    const isOrganic = targetType === 'npc' || targetType === 'player';
    const isMetal = targetType === 'vehicle';

    const flashColor = isOrganic ? 0xef4444 : isMetal ? 0xffe066 : 0xfdba74;
    const flashMat = new THREE.MeshBasicMaterial({
      color: flashColor,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const flashMesh = new THREE.Mesh(this.impactFlashGeo, flashMat);
    flashMesh.position.set(point.x + normal.x * 0.03, point.y + normal.y * 0.03, point.z + normal.z * 0.03);
    this.scene.add(flashMesh);
    this.impactFlashes.push({
      mesh: flashMesh,
      material: flashMat,
      age: 0,
      maxAge: 0.09,
    });

    const sparkCount = isOrganic ? 5 : isMetal ? 7 : 5;
    for (let i = 0; i < sparkCount; i++) {
      const color = isOrganic
        ? i % 2 === 0
          ? 0xdc2626
          : 0x991b1b
        : isMetal
          ? i % 2 === 0
            ? 0xfff3b0
            : 0xff9f1c
          : i % 2 === 0
            ? 0xffd166
            : 0xcbd5e1;

      const mat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.95,
      });
      const mesh = new THREE.Mesh(this.sparkGeo, mat);
      mesh.position.set(point.x + normal.x * 0.03, point.y + normal.y * 0.03, point.z + normal.z * 0.03);

      const speed = isOrganic ? 2.2 + Math.random() * 2.5 : 3.5 + Math.random() * 5.0;
      const vx = normal.x * speed * 0.7 + (Math.random() - 0.5) * speed;
      const vy = normal.y * speed * 0.7 + Math.random() * speed * 0.75;
      const vz = normal.z * speed * 0.7 + (Math.random() - 0.5) * speed;
      const velocity = new THREE.Vector3(vx, vy, vz);

      mesh.lookAt(point.x + vx, point.y + vy, point.z + vz);
      this.scene.add(mesh);
      this.sparks.push({
        mesh,
        material: mat,
        velocity,
        age: 0,
        maxAge: isOrganic ? 0.24 : 0.28 + Math.random() * 0.12,
        gravity: 13.0,
      });
    }
  }

  private updateVisualFX(dt: number): void {
    // Muzzle flash fade
    if (this.muzzleFlashAge < this.muzzleFlashDuration) {
      this.muzzleFlashAge += dt;
      const t = THREE.MathUtils.clamp(1 - this.muzzleFlashAge / this.muzzleFlashDuration, 0, 1);
      this.muzzleMat.opacity = t;
      this.muzzleLight.intensity = t * 4.0;
      if (t <= 0) {
        this.muzzleGroup.visible = false;
        this.muzzleLight.intensity = 0;
      }
    }

    // Bullet tracers
    for (let i = this.tracers.length - 1; i >= 0; i--) {
      const tr = this.tracers[i];
      tr.age += dt;
      if (tr.age >= tr.maxAge) {
        this.scene.remove(tr.mesh);
        tr.material.dispose();
        this.tracers.splice(i, 1);
      } else {
        const remain = 1 - tr.age / tr.maxAge;
        tr.material.opacity = remain * 0.92;
        tr.mesh.scale.x = remain;
        tr.mesh.scale.z = remain;
      }
    }

    // Impact flashes
    for (let i = this.impactFlashes.length - 1; i >= 0; i--) {
      const fl = this.impactFlashes[i];
      fl.age += dt;
      if (fl.age >= fl.maxAge) {
        this.scene.remove(fl.mesh);
        fl.material.dispose();
        this.impactFlashes.splice(i, 1);
      } else {
        const p = fl.age / fl.maxAge;
        fl.material.opacity = (1 - p) * 0.85;
        fl.mesh.scale.setScalar(1 + p * 1.3);
      }
    }

    // Impact sparks
    for (let i = this.sparks.length - 1; i >= 0; i--) {
      const sp = this.sparks[i];
      sp.age += dt;
      if (sp.age >= sp.maxAge) {
        this.scene.remove(sp.mesh);
        sp.material.dispose();
        this.sparks.splice(i, 1);
      } else {
        sp.velocity.y -= sp.gravity * dt;
        sp.mesh.position.addScaledVector(sp.velocity, dt);
        const remain = 1 - sp.age / sp.maxAge;
        sp.material.opacity = remain;
        sp.mesh.scale.setScalar(0.5 + remain * 0.65);
      }
    }
  }

  getActiveWeapon(): WeaponId {
    return this.activeWeapon;
  }

  getActiveSpec(): WeaponSpec {
    return WEAPON_SPECS[this.activeWeapon];
  }

  getAmmoInMag(weaponId: WeaponId = this.activeWeapon): number {
    return this.ammoInMag[weaponId];
  }

  getAmmoReserve(weaponId: WeaponId = this.activeWeapon): number {
    return this.ammoReserve[weaponId];
  }

  getCrosshairSpread(): number {
    const spec = WEAPON_SPECS[this.activeWeapon];
    const base = this.aiming ? spec.otsSpreadRad : spec.spreadRad;
    return base + this.bloomRad;
  }

  getState(): WeaponState {
    return {
      activeWeapon: this.activeWeapon,
      ammoInMag: { ...this.ammoInMag },
      ammoReserve: { ...this.ammoReserve },
      isReloading: this.isReloading,
      reloadProgress:
        this.isReloading && this.reloadDuration > 0
          ? THREE.MathUtils.clamp(1 - this.reloadTimer / this.reloadDuration, 0, 1)
          : 0,
      isAiming: this.aiming,
      spreadAngle: this.getCrosshairSpread(),
    };
  }

  consumeRecoilKick(): number {
    const k = this.accumulatedRecoilKick;
    this.accumulatedRecoilKick = 0;
    return k;
  }

  consumeFiredEvent(): { weaponId: WeaponId; kick: number } | null {
    const ev = this.lastFiredEvent;
    this.lastFiredEvent = null;
    return ev;
  }

  reset(): void {
    this.ammoInMag = { ...DEFAULT_AMMO_MAG };
    this.ammoReserve = { ...DEFAULT_AMMO_RESERVE };
    this.activeWeapon = 'pistol';
    this.cooldownTimer = 0;
    this.isReloading = false;
    this.reloadTimer = 0;
    this.reloadDuration = 0;
    this.aiming = false;
    this.triggerHeld = false;
    this.pendingSemiShot = false;
    this.bloomRad = 0;
    this.accumulatedRecoilKick = 0;
    this.lastFiredEvent = null;
    this.onWeaponSwitchCb?.(this.activeWeapon);
  }

  dispose(): void {
    if (this.inputAttached && this.domElement) {
      this.domElement.removeEventListener('mousedown', this.onMouseDown);
      this.domElement.removeEventListener('contextmenu', this.onContextMenu);
      this.domElement.removeEventListener('wheel', this.onWheel);
      if (typeof window !== 'undefined') {
        window.removeEventListener('mouseup', this.onMouseUp);
        window.removeEventListener('keydown', this.onKeyDown);
        window.removeEventListener('blur', this.onBlur);
      }
      this.inputAttached = false;
    }

    for (const tr of this.tracers) {
      this.scene.remove(tr.mesh);
      tr.material.dispose();
    }
    this.tracers.length = 0;

    for (const fl of this.impactFlashes) {
      this.scene.remove(fl.mesh);
      fl.material.dispose();
    }
    this.impactFlashes.length = 0;

    for (const sp of this.sparks) {
      this.scene.remove(sp.mesh);
      sp.material.dispose();
    }
    this.sparks.length = 0;

    this.scene.remove(this.muzzleGroup);
    this.scene.remove(this.muzzleLight);
    this.tracerGeo.dispose();
    this.sparkGeo.dispose();
    this.impactFlashGeo.dispose();
    this.muzzlePlaneGeo.dispose();
    this.muzzleMat.dispose();
  }
}
