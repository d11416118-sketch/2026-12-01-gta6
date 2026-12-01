import * as THREE from 'three';
import { PhysicsWorld, RAPIER } from '../core/PhysicsWorld';
import {
  CollisionGroup,
  CollisionGroups,
  EntityMetadata,
  MinimapEntity,
  Quat,
  SubsystemCallbacks,
  Vec3,
  VEHICLE_SPECS,
  VehicleControlInput,
  VehicleDriverKind,
  VehicleInfo,
  VehicleSpec,
  VehicleType,
  makeCollisionGroups,
} from '../types';
import { CardinalDir, CityLayout, RoadNode } from '../world/CityLayout';
import { VehicleMesh, VehicleParticleManager } from './VehicleMesh';

export interface SpawnVehicleOptions {
  id?: string;
  type: VehicleType;
  position: Vec3;
  yaw: number;
  driver?: VehicleDriverKind;
  startNodeId?: string;
  colorIndex?: number;
}

export interface EnterableVehicleResult {
  vehicle: VehicleInfo;
  doorPosition: Vec3;
  side: 'left' | 'right';
  distance: number;
}

export interface SetDriverResult {
  ok: boolean;
  previousDriver: VehicleDriverKind;
  vehicle: VehicleInfo | null;
}

export interface VehicleAudioState {
  inVehicle: boolean;
  speedKmh: number;
  throttle: number;
  isDrifting: boolean;
  nearestSirenDist: number;
  anySirenActive: boolean;
}

export interface ExternalObstacle {
  x: number;
  z: number;
  radius: number;
}

interface WheelRuntimeState {
  prevCompression: number;
  grounded: boolean;
  visualLocalY: number;
}

interface VehicleInstance {
  id: string;
  type: VehicleType;
  spec: VehicleSpec;
  rigidBody: RAPIER.RigidBody;
  collider: RAPIER.Collider;
  mesh: VehicleMesh;
  driver: VehicleDriverKind;
  isDynamicPoliceSpawn: boolean;

  health: number;
  maxHealth: number;
  isDestroyed: boolean;
  burningFuse: number; // > 0 counts down to explosion
  smokeAccum: number;
  fireAccum: number;
  dustAccum: number;

  headlightsOn: boolean;
  sirenActive: boolean;
  isDrifting: boolean;

  currentSteer: number;
  wheelRollRate: number;
  wheels: [WheelRuntimeState, WheelRuntimeState, WheelRuntimeState, WheelRuntimeState];

  control: VehicleControlInput;
  prevHornOrSiren: boolean;

  // Physics telemetry
  preStepVel: THREE.Vector3;
  forwardSpeed: number;
  speedKmh: number;
  yaw: number;
  flipHoldTimer: number;
  aiUpsideDownTimer: number;

  // AI navigation state
  prevNode: RoadNode | null;
  targetNode: RoadNode | null;
  nextNode: RoadNode | null;
  aiCruiseFactor: number;
  aiStuckTimer: number;
  aiReverseTimer: number;
  aiReverseSteer: number;
  aiArrivedNearTarget: boolean;
}

const OBSTACLE_RAY_GROUPS = makeCollisionGroups(
  CollisionGroup.ALL,
  CollisionGroup.WORLD | CollisionGroup.VEHICLE | CollisionGroup.PLAYER | CollisionGroup.NPC | CollisionGroup.PROP,
);

const WHEEL_SIGNS: ReadonlyArray<{ xSign: number; zSign: number; isFront: boolean }> = [
  { xSign: 1, zSign: 1, isFront: true },   // FL (+X, +Z)
  { xSign: -1, zSign: 1, isFront: true },  // FR (-X, +Z)
  { xSign: 1, zSign: -1, isFront: false }, // RL (+X, -Z)
  { xSign: -1, zSign: -1, isFront: false },// RR (-X, -Z)
];

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function wrapAngle(a: number): number {
  let r = a;
  while (r > Math.PI) r -= Math.PI * 2;
  while (r < -Math.PI) r += Math.PI * 2;
  return r;
}

function cardinalVector(dir: CardinalDir): { x: number; z: number } {
  switch (dir) {
    case 'S':
      return { x: 0, z: 1 };
    case 'N':
      return { x: 0, z: -1 };
    case 'E':
      return { x: 1, z: 0 };
    case 'W':
      return { x: -1, z: 0 };
  }
}

function hashString(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export class VehicleSystem {
  private readonly scene: THREE.Scene;
  private readonly physics: PhysicsWorld;
  private readonly cityLayout: CityLayout;
  private readonly callbacks: SubsystemCallbacks;

  readonly rootGroup = new THREE.Group();
  readonly particles: VehicleParticleManager;

  private readonly vehicles = new Map<string, VehicleInstance>();
  private readonly bodyHandleToId = new Map<number, string>();
  private readonly impactCooldowns = new Map<string, number>();
  private readonly recentDetonations = new Map<string, number>();

  private playerVehicleId: string | null = null;
  private policePursuitTarget: Vec3 | null = null;
  private nextDynamicId = 1;
  private simTimeSec = 0;
  private unsubCollision: (() => void) | null = null;

  // Reusable math scratch objects (avoid per-frame GC)
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpLeft = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpFrontLeft = new THREE.Vector3();
  private readonly tmpPos = new THREE.Vector3();

  constructor(
    scene: THREE.Scene,
    physics: PhysicsWorld,
    cityLayout: CityLayout,
    callbacks: SubsystemCallbacks = {},
  ) {
    this.scene = scene;
    this.physics = physics;
    this.cityLayout = cityLayout;
    this.callbacks = callbacks;

    this.particles = new VehicleParticleManager();
    this.rootGroup.add(this.particles.group);
    this.scene.add(this.rootGroup);

    this.unsubCollision = this.physics.onCollision(this.handleCollision);
  }

  spawnInitialVehicles(): void {
    for (const spawn of this.cityLayout.vehicleSpawns) {
      this.spawnVehicle({
        id: spawn.id,
        type: spawn.type,
        position: spawn.position,
        yaw: spawn.yaw,
        driver: spawn.driver === 'parked' ? null : 'ai',
        startNodeId: spawn.startNodeId,
        colorIndex: hashString(spawn.id),
      });
    }
  }

  spawnVehicle(opts: SpawnVehicleOptions): VehicleInfo {
    const id = opts.id ?? `veh_dyn_${this.nextDynamicId++}`;
    if (this.vehicles.has(id)) {
      this.removeVehicle(id);
    }

    const spec = VEHICLE_SPECS[opts.type];
    const startY = Math.max(opts.position.y, spec.halfExtents.y + 0.22);

    const { rigidBody, collider } = this.physics.createDynamicBox(
      { x: opts.position.x, y: startY, z: opts.position.z },
      spec.halfExtents,
      {
        mass: spec.mass,
        friction: 0.22,
        restitution: 0.08,
        linearDamping: 0.12,
        angularDamping: 0.65,
        ccd: true,
        rotationY: opts.yaw,
        collisionGroups: CollisionGroups.VEHICLE,
        entityType: 'vehicle',
        entityId: id,
        subType: opts.type,
        activeEvents: RAPIER.ActiveEvents.COLLISION_EVENTS,
      },
    );

    const mesh = new VehicleMesh(opts.type, spec, {
      colorIndex: opts.colorIndex ?? hashString(id),
    });
    const t = rigidBody.translation();
    const r = rigidBody.rotation();
    mesh.setTransform(t, r);
    this.rootGroup.add(mesh.group);

    let startNode: RoadNode | null = null;
    if (opts.startNodeId) {
      startNode = this.cityLayout.roadNodeMap.get(opts.startNodeId) ?? null;
    }
    if (!startNode && (opts.driver === 'ai' || opts.driver === 'police')) {
      startNode = this.cityLayout.nearestRoadNode(opts.position.x, opts.position.z);
    }

    let targetNode: RoadNode | null = null;
    let nextNode: RoadNode | null = null;
    if (startNode) {
      targetNode = this.pickNextRoadNode(startNode, null);
      if (targetNode) {
        nextNode = this.pickNextRoadNode(targetNode, null);
      }
    }

    const driver = opts.driver ?? null;
    const isPoliceSiren = opts.type === 'police' && driver === 'police';

    const veh: VehicleInstance = {
      id,
      type: opts.type,
      spec,
      rigidBody,
      collider,
      mesh,
      driver,
      isDynamicPoliceSpawn: false,

      health: spec.maxHealth,
      maxHealth: spec.maxHealth,
      isDestroyed: false,
      burningFuse: 0,
      smokeAccum: 0,
      fireAccum: 0,
      dustAccum: 0,

      headlightsOn: driver !== null,
      sirenActive: isPoliceSiren,
      isDrifting: false,

      currentSteer: 0,
      wheelRollRate: 0,
      wheels: [
        { prevCompression: 0, grounded: false, visualLocalY: -0.25 },
        { prevCompression: 0, grounded: false, visualLocalY: -0.25 },
        { prevCompression: 0, grounded: false, visualLocalY: -0.25 },
        { prevCompression: 0, grounded: false, visualLocalY: -0.25 },
      ],

      control: { throttle: 0, steer: 0, handbrake: false, hornOrSiren: false },
      prevHornOrSiren: false,

      preStepVel: new THREE.Vector3(),
      forwardSpeed: 0,
      speedKmh: 0,
      yaw: opts.yaw,
      flipHoldTimer: 0,
      aiUpsideDownTimer: 0,

      prevNode: startNode,
      targetNode,
      nextNode,
      aiCruiseFactor: 0.88 + (hashString(id) % 25) * 0.01,
      aiStuckTimer: 0,
      aiReverseTimer: 0,
      aiReverseSteer: 1,
      aiArrivedNearTarget: false,
    };

    if (driver === 'player') {
      this.playerVehicleId = id;
    }

    this.vehicles.set(id, veh);
    this.bodyHandleToId.set(rigidBody.handle, id);
    return this.toVehicleInfo(veh);
  }

  /**
   * Spawns a pursuing police cruiser on a nearby road node (capped to keep performance smooth).
   */
  spawnPolicePursuitVehicle(nearPos?: Vec3): VehicleInfo | null {
    const activePursuitCount = Array.from(this.vehicles.values()).filter(
      (v) => v.isDynamicPoliceSpawn && !v.isDestroyed && v.driver === 'police',
    ).length;
    if (activePursuitCount >= 4) {
      return null;
    }

    const ref = nearPos ?? this.policePursuitTarget ?? this.cityLayout.playerSpawn.position;
    const spawn = this.cityLayout.getPoliceSpawnNear(ref.x, ref.z, 36, 82);

    // Ensure spawn spot isn't directly overlapping an existing vehicle
    for (const v of this.vehicles.values()) {
      const vt = v.rigidBody.translation();
      if (Math.hypot(vt.x - spawn.position.x, vt.z - spawn.position.z) < 6.5) {
        return null;
      }
    }

    const info = this.spawnVehicle({
      type: 'police',
      position: spawn.position,
      yaw: spawn.yaw,
      driver: 'police',
      startNodeId: spawn.nodeId,
    });
    const inst = this.vehicles.get(info.id);
    if (inst) {
      inst.isDynamicPoliceSpawn = true;
      inst.sirenActive = true;
      inst.headlightsOn = true;
    }
    return this.getVehicle(info.id);
  }

  removeVehicle(id: string): void {
    const veh = this.vehicles.get(id);
    if (!veh) return;
    if (this.playerVehicleId === id) {
      this.playerVehicleId = null;
    }
    this.bodyHandleToId.delete(veh.rigidBody.handle);
    this.physics.removeRigidBody(veh.rigidBody);
    veh.mesh.dispose();
    this.vehicles.delete(id);
  }

  setPolicePursuitTarget(target: Vec3 | null): void {
    this.policePursuitTarget = target ? { ...target } : null;
  }

  setPlayerInput(input: VehicleControlInput): void {
    if (!this.playerVehicleId) return;
    this.setVehicleControl(this.playerVehicleId, input);
  }

  setVehicleControl(vehicleId: string, input: VehicleControlInput): void {
    const veh = this.vehicles.get(vehicleId);
    if (!veh || veh.isDestroyed) return;

    const hornPressed = Boolean(input.hornOrSiren);
    if (hornPressed && !veh.prevHornOrSiren) {
      if (veh.type === 'police') {
        veh.sirenActive = !veh.sirenActive;
      }
    }
    veh.prevHornOrSiren = hornPressed;

    veh.control.throttle = clamp(input.throttle, -1, 1);
    veh.control.steer = clamp(input.steer, -1, 1);
    veh.control.handbrake = Boolean(input.handbrake);
    veh.control.hornOrSiren = hornPressed;
  }

  togglePlayerHornOrSiren(): boolean {
    if (!this.playerVehicleId) return false;
    const veh = this.vehicles.get(this.playerVehicleId);
    if (!veh) return false;
    if (veh.type === 'police') {
      veh.sirenActive = !veh.sirenActive;
      return veh.sirenActive;
    }
    return false;
  }

  toggleHeadlights(vehicleId?: string): boolean {
    const targetId = vehicleId ?? this.playerVehicleId;
    if (!targetId) return false;
    const veh = this.vehicles.get(targetId);
    if (!veh || veh.isDestroyed) return false;
    veh.headlightsOn = !veh.headlightsOn;
    return veh.headlightsOn;
  }

  uprightVehicle(vehicleId: string): boolean {
    const veh = this.vehicles.get(vehicleId);
    if (!veh) return false;
    const t = veh.rigidBody.translation();
    const yaw = this.computeYawFromBody(veh.rigidBody);
    const half = yaw * 0.5;
    veh.rigidBody.resetForces(false);
    veh.rigidBody.resetTorques(false);
    veh.rigidBody.setTranslation({ x: t.x, y: t.y + 0.55, z: t.z }, true);
    veh.rigidBody.setRotation({ x: 0, y: Math.sin(half), z: 0, w: Math.cos(half) }, true);
    veh.rigidBody.setLinvel({ x: 0, y: 0, z: 0 }, true);
    veh.rigidBody.setAngvel({ x: 0, y: 0, z: 0 }, true);
    veh.flipHoldTimer = 0;
    veh.aiUpsideDownTimer = 0;
    return true;
  }

  findNearestEnterableVehicle(pos: Vec3, maxDist = 3.8): EnterableVehicleResult | null {
    let best: EnterableVehicleResult | null = null;
    let bestDist = maxDist;

    for (const veh of this.vehicles.values()) {
      if (veh.isDestroyed) continue;
      const t = veh.rigidBody.translation();
      const centerDist = Math.hypot(t.x - pos.x, t.z - pos.z);
      if (centerDist > maxDist + veh.spec.halfExtents.z + 1.2) continue;

      const { left, right } = this.computeEntryPoints(veh);
      const distLeft = Math.hypot(left.x - pos.x, left.z - pos.z);
      const distRight = Math.hypot(right.x - pos.x, right.z - pos.z);

      const leftClear = this.isPointClearFromCenter(veh, left);
      const rightClear = this.isPointClearFromCenter(veh, right);

      let chosenDoor = left;
      let chosenSide: 'left' | 'right' = 'left';
      let chosenDist = distLeft;

      if (!leftClear && rightClear) {
        chosenDoor = right;
        chosenSide = 'right';
        chosenDist = distRight;
      } else if (leftClear && rightClear && distRight + 0.35 < distLeft) {
        chosenDoor = right;
        chosenSide = 'right';
        chosenDist = distRight;
      }

      // Also accept proximity to vehicle body if player stands by hood/trunk
      const bodyEdgeDist = Math.max(0, centerDist - veh.spec.halfExtents.z * 0.8);
      const effectiveDist = Math.min(chosenDist, bodyEdgeDist + 0.65);

      if (effectiveDist <= bestDist && Math.abs(t.y - pos.y) < 2.6) {
        bestDist = effectiveDist;
        best = {
          vehicle: this.toVehicleInfo(veh),
          doorPosition: chosenDoor,
          side: chosenSide,
          distance: effectiveDist,
        };
      }
    }

    return best;
  }

  getSafeExitPosition(vehicleId: string): Vec3 | null {
    const veh = this.vehicles.get(vehicleId);
    if (!veh) return null;

    const t = veh.rigidBody.translation();
    const { left, right } = this.computeEntryPoints(veh);
    const forward = this.getBasisForward(veh.rigidBody);
    const rear = {
      x: t.x - forward.x * (veh.spec.halfExtents.z + 1.25),
      y: t.y,
      z: t.z - forward.z * (veh.spec.halfExtents.z + 1.25),
    };
    const front = {
      x: t.x + forward.x * (veh.spec.halfExtents.z + 1.25),
      y: t.y,
      z: t.z + forward.z * (veh.spec.halfExtents.z + 1.25),
    };
    const roof = {
      x: t.x,
      y: t.y + veh.spec.halfExtents.y + 1.25,
      z: t.z,
    };

    const candidates = [left, right, rear, front, roof];
    for (const c of candidates) {
      if (this.isPointClearFromCenter(veh, c)) {
        return this.snapExitPointToGround(c);
      }
    }
    return this.snapExitPointToGround(roof);
  }

  setDriver(vehicleId: string, driver: VehicleDriverKind): SetDriverResult {
    const veh = this.vehicles.get(vehicleId);
    if (!veh || veh.isDestroyed) {
      return { ok: false, previousDriver: veh?.driver ?? null, vehicle: veh ? this.toVehicleInfo(veh) : null };
    }

    const previousDriver = veh.driver;

    // Ensure at most one vehicle has 'player' as driver
    if (driver === 'player' && this.playerVehicleId && this.playerVehicleId !== vehicleId) {
      const prevPlayerVeh = this.vehicles.get(this.playerVehicleId);
      if (prevPlayerVeh && prevPlayerVeh.driver === 'player') {
        prevPlayerVeh.driver = null;
        prevPlayerVeh.control = { throttle: 0, steer: 0, handbrake: false, hornOrSiren: false };
      }
      this.playerVehicleId = null;
    }

    veh.driver = driver;
    veh.control = { throttle: 0, steer: 0, handbrake: false, hornOrSiren: false };
    veh.prevHornOrSiren = false;
    veh.aiStuckTimer = 0;
    veh.aiReverseTimer = 0;

    if (driver === 'player') {
      this.playerVehicleId = vehicleId;
      veh.headlightsOn = true;
      // Right car slightly if mildly tilted when player enters
      const up = this.getBasisUp(veh.rigidBody);
      if (up.y < 0.45) {
        this.uprightVehicle(vehicleId);
      }
    } else {
      if (this.playerVehicleId === vehicleId) {
        this.playerVehicleId = null;
      }
      if (driver === 'ai') {
        const t = veh.rigidBody.translation();
        veh.prevNode = this.cityLayout.nearestRoadNode(t.x, t.z);
        veh.targetNode = this.pickNextRoadNode(veh.prevNode, null);
        veh.nextNode = veh.targetNode ? this.pickNextRoadNode(veh.targetNode, null) : null;
        veh.headlightsOn = true;
      } else if (driver === 'police') {
        const t = veh.rigidBody.translation();
        veh.prevNode = this.cityLayout.nearestRoadNode(t.x, t.z);
        veh.targetNode = this.pickNextRoadNode(veh.prevNode, this.policePursuitTarget);
        veh.nextNode = null;
        veh.headlightsOn = true;
        veh.sirenActive = true;
      } else {
        veh.sirenActive = false;
      }
    }

    return {
      ok: true,
      previousDriver,
      vehicle: this.toVehicleInfo(veh),
    };
  }

  applyDamage(
    vehicleId: string,
    amount: number,
    _hitPos?: Vec3,
    sourceType: 'weapon' | 'explosion' | 'collision' = 'weapon',
  ): void {
    const veh = this.vehicles.get(vehicleId);
    if (!veh || veh.isDestroyed || amount <= 0) return;

    veh.health = Math.max(0, veh.health - amount);
    if (veh.health <= 0) {
      if (sourceType === 'explosion' || veh.burningFuse > 0) {
        // Immediate detonation if struck while burning or caught in another blast
        this.detonateVehicle(veh);
      } else {
        // Brief dramatic engine-fire warning before explosion
        veh.burningFuse = 1.35;
      }
    }
  }

  applyExplosion(origin: Vec3, radius: number, maxDamage: number, excludeVehicleId?: string): void {
    if (radius <= 0) return;
    if (excludeVehicleId) {
      const detTime = this.recentDetonations.get(excludeVehicleId);
      if (detTime !== undefined && this.simTimeSec - detTime < 0.08) {
        return;
      }
    }
    for (const veh of this.vehicles.values()) {
      if (veh.id === excludeVehicleId || veh.isDestroyed) continue;
      const t = veh.rigidBody.translation();
      const dist = Math.hypot(t.x - origin.x, t.y - origin.y, t.z - origin.z);
      if (dist >= radius) continue;
      const dmg = maxDamage * (1 - dist / radius);
      if (veh.burningFuse <= 0 && veh.health - dmg <= 0) {
        // Slight stagger on chain explosions
        veh.health = 0;
        veh.burningFuse = 0.22 + (dist / radius) * 0.25;
      } else {
        this.applyDamage(veh.id, dmg, origin, 'explosion');
      }
    }
  }

  /**
   * Called right before each Rapier world.step(1/60) inside PhysicsWorld.step().
   * Applies raycast 4-wheel suspension, drive/brake forces, lateral tire grip, and anti-roll stability.
   */
  fixedUpdate(fixedDt: number): void {
    for (const veh of this.vehicles.values()) {
      const body = veh.rigidBody;
      body.resetForces(false);
      body.resetTorques(false);
      const linvel = body.linvel();
      veh.preStepVel.set(linvel.x, linvel.y, linvel.z);

      const pos = body.translation();
      const rot = body.rotation();
      this.tmpPos.set(pos.x, pos.y, pos.z);
      this.tmpQuat.set(rot.x, rot.y, rot.z, rot.w);

      this.tmpLeft.set(1, 0, 0).applyQuaternion(this.tmpQuat).normalize();
      this.tmpUp.set(0, 1, 0).applyQuaternion(this.tmpQuat).normalize();
      this.tmpForward.set(0, 0, 1).applyQuaternion(this.tmpQuat).normalize();

      const spec = veh.spec;
      veh.yaw = Math.atan2(this.tmpForward.x, this.tmpForward.z);
      veh.forwardSpeed = veh.preStepVel.dot(this.tmpForward);
      veh.speedKmh = Math.hypot(veh.preStepVel.x, veh.preStepVel.z) * 3.6;

      // Upright / anti-stuck assistance when flipped
      if (this.tmpUp.y < 0.35) {
        if (veh.driver === 'player') {
          const trying =
            Math.abs(veh.control.steer) > 0.2 ||
            Math.abs(veh.control.throttle) > 0.2 ||
            veh.control.handbrake;
          if (trying) {
            veh.flipHoldTimer += fixedDt;
            if (veh.flipHoldTimer > 0.5) {
              this.uprightVehicle(veh.id);
              continue;
            }
          } else {
            veh.flipHoldTimer = 0;
          }
        } else if ((veh.driver === 'ai' || veh.driver === 'police') && !veh.isDestroyed) {
          veh.aiUpsideDownTimer += fixedDt;
          if (veh.aiUpsideDownTimer > 1.8) {
            this.uprightVehicle(veh.id);
            continue;
          }
        }
      } else {
        veh.flipHoldTimer = 0;
        veh.aiUpsideDownTimer = 0;
      }

      // Compute suspension mount Y so static ride clearance is ~0.22m above flat road
      const staticComp = (spec.mass * 9.81 * 0.25) / spec.suspensionStiffness;
      const mountLocalY = -(0.22 + spec.halfExtents.y) + spec.suspensionRestLength - staticComp + spec.wheelRadius;
      const maxRayDist = spec.suspensionRestLength + spec.wheelRadius;
      const downDir = { x: -this.tmpUp.x, y: -this.tmpUp.y, z: -this.tmpUp.z };

      const canSupport = this.tmpUp.y > 0.25;
      const wheelComps: [number, number, number, number] = [0, 0, 0, 0];
      let groundedFront = 0;
      let groundedRear = 0;

      for (let i = 0; i < 4; i++) {
        const ws = WHEEL_SIGNS[i];
        const wState = veh.wheels[i];
        const wx = ws.xSign * spec.trackHalf;
        const wz = ws.zSign * spec.wheelBaseHalf;

        const origin = {
          x: this.tmpPos.x + this.tmpLeft.x * wx + this.tmpUp.x * mountLocalY + this.tmpForward.x * wz,
          y: this.tmpPos.y + this.tmpLeft.y * wx + this.tmpUp.y * mountLocalY + this.tmpForward.y * wz,
          z: this.tmpPos.z + this.tmpLeft.z * wx + this.tmpUp.z * mountLocalY + this.tmpForward.z * wz,
        };

        const hit = canSupport
          ? this.physics.raycast(origin, downDir, maxRayDist, {
              collisionGroups: CollisionGroups.VEHICLE_WHEEL_RAY,
              excludeRigidBody: body,
            })
          : null;

        if (hit) {
          const currentLen = hit.distance - spec.wheelRadius;
          const comp = clamp(spec.suspensionRestLength - currentLen, 0, spec.suspensionRestLength);
          const compVel = (comp - wState.prevCompression) / fixedDt;
          wState.prevCompression = comp;
          wState.grounded = true;
          wheelComps[i] = comp;

          if (ws.isFront) groundedFront++;
          else groundedRear++;

          const rawSpring = comp * spec.suspensionStiffness + compVel * spec.suspensionDamping;
          const springForce = clamp(rawSpring, 0, spec.mass * 9.81 * 1.1) * Math.max(0.25, hit.normal.y);

          body.addForceAtPoint(
            {
              x: this.tmpUp.x * springForce,
              y: this.tmpUp.y * springForce,
              z: this.tmpUp.z * springForce,
            },
            origin,
            true,
          );

          wState.visualLocalY = clamp(
            mountLocalY - currentLen,
            mountLocalY - spec.suspensionRestLength,
            mountLocalY - 0.05,
          );
        } else {
          wState.prevCompression = 0;
          wState.grounded = false;
          wState.visualLocalY = mountLocalY - spec.suspensionRestLength;
        }
      }

      // Anti-roll bars for front & rear axles
      const antiRollStiffness = spec.suspensionStiffness * 0.28;
      if (groundedFront > 0) {
        const antiRollF = (wheelComps[0] - wheelComps[1]) * antiRollStiffness;
        const pFL = {
          x: this.tmpPos.x + this.tmpLeft.x * spec.trackHalf + this.tmpForward.x * spec.wheelBaseHalf,
          y: this.tmpPos.y,
          z: this.tmpPos.z + this.tmpLeft.z * spec.trackHalf + this.tmpForward.z * spec.wheelBaseHalf,
        };
        const pFR = {
          x: this.tmpPos.x - this.tmpLeft.x * spec.trackHalf + this.tmpForward.x * spec.wheelBaseHalf,
          y: this.tmpPos.y,
          z: this.tmpPos.z - this.tmpLeft.z * spec.trackHalf + this.tmpForward.z * spec.wheelBaseHalf,
        };
        body.addForceAtPoint(
          { x: -this.tmpUp.x * antiRollF, y: -this.tmpUp.y * antiRollF, z: -this.tmpUp.z * antiRollF },
          pFL,
          true,
        );
        body.addForceAtPoint(
          { x: this.tmpUp.x * antiRollF, y: this.tmpUp.y * antiRollF, z: this.tmpUp.z * antiRollF },
          pFR,
          true,
        );
      }
      if (groundedRear > 0) {
        const antiRollR = (wheelComps[2] - wheelComps[3]) * antiRollStiffness;
        const pRL = {
          x: this.tmpPos.x + this.tmpLeft.x * spec.trackHalf - this.tmpForward.x * spec.wheelBaseHalf,
          y: this.tmpPos.y,
          z: this.tmpPos.z + this.tmpLeft.z * spec.trackHalf - this.tmpForward.z * spec.wheelBaseHalf,
        };
        const pRR = {
          x: this.tmpPos.x - this.tmpLeft.x * spec.trackHalf - this.tmpForward.x * spec.wheelBaseHalf,
          y: this.tmpPos.y,
          z: this.tmpPos.z - this.tmpLeft.z * spec.trackHalf - this.tmpForward.z * spec.wheelBaseHalf,
        };
        body.addForceAtPoint(
          { x: -this.tmpUp.x * antiRollR, y: -this.tmpUp.y * antiRollR, z: -this.tmpUp.z * antiRollR },
          pRL,
          true,
        );
        body.addForceAtPoint(
          { x: this.tmpUp.x * antiRollR, y: this.tmpUp.y * antiRollR, z: this.tmpUp.z * antiRollR },
          pRR,
          true,
        );
      }

      const groundedCount = groundedFront + groundedRear;
      const input = veh.control;

      // Speed-sensitive steering slew
      const speedFactor = 1 / (1 + Math.pow(Math.abs(veh.forwardSpeed) / 16, 1.35));
      const desiredSteer = veh.isDestroyed ? 0 : clamp(input.steer, -1, 1) * spec.maxSteerRad * speedFactor;
      const maxSteerDelta = 6.2 * fixedDt;
      veh.currentSteer += clamp(desiredSteer - veh.currentSteer, -maxSteerDelta, maxSteerDelta);

      if (groundedCount > 0 && canSupport) {
        const groundRatio = groundedCount / 4;
        const maxSpeedMs = spec.maxSpeedKmh / 3.6;

        // Longitudinal force (drive / brake / reverse / parked hold)
        let fLong = 0;
        if (veh.isDestroyed || veh.driver === null) {
          const maxHold = spec.mass * (Math.abs(veh.forwardSpeed) < 2.0 ? 11.0 : 4.2);
          fLong = -Math.sign(veh.forwardSpeed) * Math.min(maxHold, (Math.abs(veh.forwardSpeed) * spec.mass) / fixedDt);
        } else if (input.handbrake) {
          if (Math.abs(veh.forwardSpeed) > 0.15) {
            fLong =
              -Math.sign(veh.forwardSpeed) *
              Math.min(spec.brakeForce * 0.9, (Math.abs(veh.forwardSpeed) * spec.mass) / fixedDt);
          }
        } else {
          const throttle = clamp(input.throttle, -1, 1);
          if (throttle > 0.05) {
            if (veh.forwardSpeed < -0.8) {
              fLong = spec.brakeForce;
            } else if (veh.forwardSpeed < maxSpeedMs) {
              const ratio = Math.max(0, veh.forwardSpeed / maxSpeedMs);
              fLong = throttle * spec.engineForce * (1 - 0.3 * ratio);
            }
          } else if (throttle < -0.05) {
            if (veh.forwardSpeed > 0.8) {
              fLong = -Math.abs(throttle) * spec.brakeForce;
            } else if (veh.forwardSpeed > -maxSpeedMs * 0.45) {
              fLong = throttle * spec.engineForce * 0.72;
            }
          } else {
            fLong = -veh.forwardSpeed * spec.mass * 0.7;
          }
        }

        if (fLong !== 0) {
          const scaledLong = fLong * groundRatio;
          body.addForce(
            {
              x: this.tmpForward.x * scaledLong,
              y: this.tmpForward.y * scaledLong,
              z: this.tmpForward.z * scaledLong,
            },
            true,
          );
        }

        // Front & rear axle lateral tire friction + handbrake drift
        const cosS = Math.cos(veh.currentSteer);
        const sinS = Math.sin(veh.currentSteer);
        this.tmpFrontLeft.set(
          this.tmpLeft.x * cosS - this.tmpForward.x * sinS,
          this.tmpLeft.y * cosS - this.tmpForward.y * sinS,
          this.tmpLeft.z * cosS - this.tmpForward.z * sinS,
        ).normalize();

        const frontAxleWorld = {
          x: this.tmpPos.x + this.tmpForward.x * spec.wheelBaseHalf,
          y: this.tmpPos.y - 0.06,
          z: this.tmpPos.z + this.tmpForward.z * spec.wheelBaseHalf,
        };
        const rearAxleWorld = {
          x: this.tmpPos.x - this.tmpForward.x * spec.wheelBaseHalf,
          y: this.tmpPos.y - 0.06,
          z: this.tmpPos.z - this.tmpForward.z * spec.wheelBaseHalf,
        };

        const vFront = body.velocityAtPoint(frontAxleWorld);
        const vRear = body.velocityAtPoint(rearAxleWorld);

        const vLatFront =
          vFront.x * this.tmpFrontLeft.x + vFront.y * this.tmpFrontLeft.y + vFront.z * this.tmpFrontLeft.z;
        const vLatRear =
          vRear.x * this.tmpLeft.x + vRear.y * this.tmpLeft.y + vRear.z * this.tmpLeft.z;

        const frontGrip = input.handbrake && !veh.isDestroyed ? spec.lateralGrip * 0.9 : spec.lateralGrip;
        const rearGrip = input.handbrake && !veh.isDestroyed ? spec.driftGrip : spec.lateralGrip;

        if (groundedFront > 0) {
          const maxFront = (Math.abs(vLatFront) * spec.mass * 0.5) / fixedDt;
          const magF = clamp(-vLatFront * frontGrip * (spec.mass * 0.5) * (groundedFront / 2), -maxFront, maxFront);
          body.addForceAtPoint(
            {
              x: this.tmpFrontLeft.x * magF,
              y: this.tmpFrontLeft.y * magF,
              z: this.tmpFrontLeft.z * magF,
            },
            frontAxleWorld,
            true,
          );
        }

        if (groundedRear > 0) {
          const maxRear = (Math.abs(vLatRear) * spec.mass * 0.5) / fixedDt;
          const magR = clamp(-vLatRear * rearGrip * (spec.mass * 0.5) * (groundedRear / 2), -maxRear, maxRear);
          body.addForceAtPoint(
            {
              x: this.tmpLeft.x * magR,
              y: this.tmpLeft.y * magR,
              z: this.tmpLeft.z * magR,
            },
            rearAxleWorld,
            true,
          );
        }

        veh.isDrifting =
          !veh.isDestroyed &&
          veh.driver !== null &&
          Math.abs(veh.forwardSpeed) > 6.0 &&
          (Math.abs(vLatRear) > 3.1 || (input.handbrake && Math.abs(veh.currentSteer) > 0.1));

        // Mild roll/pitch stabilization torque so fast turns feel planted
        const angVel = body.angvel();
        this.tmpVecA.set(angVel.x, angVel.y, angVel.z);
        const rollVel = this.tmpVecA.dot(this.tmpForward);
        const pitchVel = this.tmpVecA.dot(this.tmpLeft);
        this.tmpVecB.crossVectors(this.tmpUp, new THREE.Vector3(0, 1, 0));
        const alignGain = spec.mass * 3.8;
        const dampGain = spec.mass * 0.85;
        body.addTorque(
          {
            x: this.tmpVecB.x * alignGain - this.tmpForward.x * rollVel * dampGain - this.tmpLeft.x * pitchVel * dampGain,
            y: 0,
            z: this.tmpVecB.z * alignGain - this.tmpForward.z * rollVel * dampGain - this.tmpLeft.z * pitchVel * dampGain,
          },
          true,
        );
      } else {
        veh.isDrifting = false;
      }

      veh.wheelRollRate = veh.forwardSpeed / spec.wheelRadius;
    }
  }

  /**
   * Frame update: updates AI traffic/police steering, burning/smoke/drift particles,
   * siren strobes, and Three.js mesh transforms.
   */
  update(
    dt: number,
    simTimeSec: number,
    externalObstacles: ReadonlyArray<ExternalObstacle> = [],
  ): void {
    this.simTimeSec = simTimeSec;

    // Prune expired collision cooldowns occasionally
    if (this.impactCooldowns.size > 64) {
      for (const [k, exp] of this.impactCooldowns) {
        if (simTimeSec > exp) this.impactCooldowns.delete(k);
      }
    }

    const toDetonate: VehicleInstance[] = [];

    for (const veh of this.vehicles.values()) {
      if (!veh.isDestroyed) {
        if (veh.driver === 'ai') {
          this.updateAiTrafficDriver(veh, dt, simTimeSec, externalObstacles);
        } else if (veh.driver === 'police') {
          this.updatePolicePursuitDriver(veh, dt, simTimeSec, externalObstacles);
        }
      }

      // Burning fuse countdown -> explosion
      if (!veh.isDestroyed && veh.burningFuse > 0) {
        veh.burningFuse -= dt;
        if (veh.burningFuse <= 0) {
          toDetonate.push(veh);
        }
      }

      // Update damage smoke, fire, and drift dust emitters
      this.updateVehicleVfx(veh, dt);
    }

    for (const veh of toDetonate) {
      if (!veh.isDestroyed) {
        this.detonateVehicle(veh);
      }
    }

    this.syncMeshes(dt);
    this.particles.update(dt);
  }

  syncMeshes(dt = 1 / 60): void {
    for (const veh of this.vehicles.values()) {
      const t = veh.rigidBody.translation();
      const r = veh.rigidBody.rotation();
      veh.mesh.setTransform(t, r);

      const spinDelta = veh.wheelRollRate * dt;
      for (let i = 0; i < 4; i++) {
        veh.mesh.setWheelState(i as 0 | 1 | 2 | 3, veh.wheels[i].visualLocalY, veh.currentSteer, spinDelta);
      }

      const isBraking =
        !veh.isDestroyed &&
        veh.driver !== null &&
        (veh.control.handbrake ||
          (veh.control.throttle < -0.1 && veh.forwardSpeed > 0.6) ||
          (veh.control.throttle > 0.1 && veh.forwardSpeed < -0.6) ||
          (veh.driver !== 'player' && Math.abs(veh.control.throttle) < 0.05 && veh.speedKmh < 3));
      const isReversing = !veh.isDestroyed && veh.driver !== null && veh.control.throttle < -0.1 && veh.forwardSpeed <= 0.6;

      veh.mesh.setLightsState(isBraking, isReversing, veh.headlightsOn);
      veh.mesh.updateSiren(veh.sirenActive, dt);
      veh.mesh.setDestroyed(veh.isDestroyed);
    }
  }

  private updateVehicleVfx(veh: VehicleInstance, dt: number): void {
    if (veh.isDestroyed) {
      // Lingering post-explosion wreck smoke
      veh.smokeAccum += dt * 5;
      if (veh.smokeAccum >= 1) {
        veh.smokeAccum -= 1;
        veh.mesh.getHoodWorldPosition(this.tmpVecA);
        this.particles.emitDamageSmoke(this.tmpVecA, true);
      }
      return;
    }

    // Tire drift dust
    if (veh.isDrifting) {
      veh.dustAccum += dt * 22;
      if (veh.dustAccum >= 1) {
        veh.dustAccum -= 1;
        veh.mesh.getRearWheelWorldPosition('left', this.tmpVecA);
        this.particles.emitDriftDust(this.tmpVecA);
        veh.mesh.getRearWheelWorldPosition('right', this.tmpVecB);
        this.particles.emitDriftDust(this.tmpVecB);
      }
    }

    const hpRatio = veh.health / veh.maxHealth;
    if (hpRatio <= 0.55) {
      const heavy = hpRatio <= 0.3;
      veh.smokeAccum += dt * (heavy ? 18 : 9);
      if (veh.smokeAccum >= 1) {
        veh.smokeAccum -= 1;
        veh.mesh.getHoodWorldPosition(this.tmpVecA);
        this.particles.emitDamageSmoke(this.tmpVecA, heavy);
      }
    }

    if (hpRatio <= 0.18 || veh.burningFuse > 0) {
      veh.fireAccum += dt * 28;
      if (veh.fireAccum >= 1) {
        veh.fireAccum -= 1;
        veh.mesh.getHoodWorldPosition(this.tmpVecA);
        this.particles.emitEngineFire(this.tmpVecA);
      }
    }
  }

  private detonateVehicle(veh: VehicleInstance): void {
    if (veh.isDestroyed) return;
    veh.isDestroyed = true;
    veh.health = 0;
    veh.burningFuse = 0;
    veh.sirenActive = false;
    veh.headlightsOn = false;
    veh.control = { throttle: 0, steer: 0, handbrake: false, hornOrSiren: false };

    const t = veh.rigidBody.translation();
    const origin: Vec3 = { x: t.x, y: t.y + 0.3, z: t.z };
    const radius = 9.5;
    const impulse = 1900;

    // Hop & slightly tilt the wrecked chassis for visceral impact
    veh.rigidBody.resetForces(false);
    veh.rigidBody.resetTorques(false);
    veh.rigidBody.applyImpulse(
      { x: (Math.random() - 0.5) * 450, y: veh.spec.mass * 4.4, z: (Math.random() - 0.5) * 450 },
      true,
    );
    veh.rigidBody.applyTorqueImpulse(
      { x: (Math.random() - 0.5) * 700, y: (Math.random() - 0.5) * 350, z: (Math.random() - 0.5) * 700 },
      true,
    );

    this.particles.spawnExplosion(origin, radius);
    this.physics.applyRadialExplosion(origin, radius, impulse, [veh.id]);
    this.applyExplosion(origin, radius, 115, veh.id);
    this.recentDetonations.set(veh.id, this.simTimeSec);

    this.callbacks.onExplosion?.({
      origin,
      radius,
      maxDamage: 115,
      impulse,
      source: 'vehicle',
      sourceId: veh.id,
    });
  }

  private updateAiTrafficDriver(
    veh: VehicleInstance,
    dt: number,
    simTimeSec: number,
    externalObstacles: ReadonlyArray<ExternalObstacle>,
  ): void {
    const pos = veh.rigidBody.translation();
    const yaw = this.computeYawFromBody(veh.rigidBody);
    const fwdX = Math.sin(yaw);
    const fwdZ = Math.cos(yaw);

    // Handle short reverse recovery if wedged against a static obstacle
    if (veh.aiReverseTimer > 0) {
      veh.aiReverseTimer -= dt;
      veh.control.throttle = -0.65;
      veh.control.steer = veh.aiReverseSteer;
      veh.control.handbrake = false;
      return;
    }

    if (!veh.targetNode) {
      const nearest = this.cityLayout.nearestRoadNode(pos.x, pos.z);
      veh.prevNode = nearest;
      veh.targetNode = this.pickNextRoadNode(nearest, null);
      veh.nextNode = veh.targetNode ? this.pickNextRoadNode(veh.targetNode, null) : null;
    }

    const target = veh.targetNode;
    if (!target) {
      veh.control = { throttle: 0, steer: 0, handbrake: true };
      return;
    }

    const dx = target.x - pos.x;
    const dz = target.z - pos.z;
    const distToTarget = Math.hypot(dx, dz);
    const targetDir = cardinalVector(target.dir);
    const alongRemaining = dx * targetDir.x + dz * targetDir.z;

    const switchDist = target.kind === 'entry' ? 1.8 : 2.8;
    const passDist = target.kind === 'entry' ? 4.5 : 6.0;
    if (distToTarget < switchDist || (distToTarget < passDist && alongRemaining < 0.35)) {
      veh.prevNode = target;
      veh.targetNode = veh.nextNode ?? this.pickNextRoadNode(target, null);
      veh.nextNode = veh.targetNode ? this.pickNextRoadNode(veh.targetNode, null) : null;
    }

    const activeTarget = veh.targetNode!;
    const aimPoint = this.computeTrafficAimPoint(veh, pos, activeTarget);

    const aimYaw = Math.atan2(aimPoint.x - pos.x, aimPoint.z - pos.z);
    const yawErr = wrapAngle(aimYaw - yaw);
    const steer = clamp(yawErr * 1.85, -1, 1);

    const isTurning =
      veh.prevNode !== null &&
      veh.prevNode.kind === 'entry' &&
      activeTarget.kind === 'exit' &&
      veh.prevNode.dir !== activeTarget.dir;
    let desiredSpeed = (isTurning ? 6.2 : 10.2) * veh.aiCruiseFactor;

    // 1. Traffic light obedience before intersection entry stop line
    if (activeTarget.kind === 'entry') {
      const tDir = cardinalVector(activeTarget.dir);
      const distBeforeStop = (activeTarget.x - pos.x) * tDir.x + (activeTarget.z - pos.z) * tDir.z;
      if (
        distBeforeStop > 0.3 &&
        distBeforeStop < 16.5 &&
        this.cityLayout.shouldStopAtIntersection(simTimeSec, activeTarget.axis, activeTarget.intersectionIndex)
      ) {
        if (distBeforeStop <= 3.0) {
          desiredSpeed = 0;
        } else {
          const factor = clamp((distBeforeStop - 3.0) / 13.5, 0, 1);
          desiredSpeed = Math.min(desiredSpeed, factor * 8.5);
        }
      }
    }

    // 2. Forward vehicle / pedestrian / player / prop obstacle detection
    const rayRange = clamp(7.5 + Math.max(0, veh.forwardSpeed) * 0.9, 7.5, 16.5);
    const obsHit = this.detectForwardObstacle(veh, pos, fwdX, fwdZ, rayRange, externalObstacles);
    if (obsHit.distance < rayRange) {
      if (obsHit.distance < 4.4) {
        desiredSpeed = 0;
      } else {
        const obsFactor = clamp((obsHit.distance - 4.4) / (rayRange - 4.4), 0, 1);
        desiredSpeed = Math.min(desiredSpeed, obsFactor * 8.0);
      }

      // Recover only if wedged against a static world/prop obstacle, never plow through red lights or pedestrians
      if (
        desiredSpeed < 0.5 &&
        Math.abs(veh.forwardSpeed) < 0.5 &&
        (obsHit.kind === 'world' || obsHit.kind === 'prop')
      ) {
        veh.aiStuckTimer += dt;
        if (veh.aiStuckTimer > 2.2) {
          veh.aiStuckTimer = 0;
          veh.aiReverseTimer = 1.0;
          veh.aiReverseSteer = steer >= 0 ? -0.8 : 0.8;
          return;
        }
      } else {
        veh.aiStuckTimer = 0;
      }
    } else {
      veh.aiStuckTimer = 0;
    }

    this.applyAiThrottleAndBrake(veh, desiredSpeed, steer);
  }

  private updatePolicePursuitDriver(
    veh: VehicleInstance,
    dt: number,
    simTimeSec: number,
    externalObstacles: ReadonlyArray<ExternalObstacle>,
  ): void {
    const targetPos = this.policePursuitTarget;
    if (!targetPos) {
      veh.aiArrivedNearTarget = false;
      this.updateAiTrafficDriver(veh, dt, simTimeSec, externalObstacles);
      return;
    }

    const pos = veh.rigidBody.translation();
    const yaw = this.computeYawFromBody(veh.rigidBody);
    const fwdX = Math.sin(yaw);
    const fwdZ = Math.cos(yaw);

    if (veh.aiReverseTimer > 0) {
      veh.aiReverseTimer -= dt;
      veh.control.throttle = -0.85;
      veh.control.steer = veh.aiReverseSteer;
      veh.control.handbrake = false;
      return;
    }

    const distToPlayer = Math.hypot(targetPos.x - pos.x, targetPos.z - pos.z);
    veh.aiArrivedNearTarget = distToPlayer < 11.5;

    // Check direct line of sight to pursuit target against static city buildings
    const toTargetDir = { x: targetPos.x - pos.x, y: 0, z: targetPos.z - pos.z };
    const worldHit =
      distToPlayer > 1.0
        ? this.physics.raycast({ x: pos.x, y: pos.y + 0.4, z: pos.z }, toTargetDir, distToPlayer - 1.0, {
            collisionGroups: CollisionGroups.CAMERA_RAY,
          })
        : null;

    let aimX = targetPos.x;
    let aimZ = targetPos.z;

    if (distToPlayer > 24 && worldHit) {
      // Navigate along city road graph toward the pursuit target
      if (!veh.targetNode) {
        const nearest = this.cityLayout.nearestRoadNode(pos.x, pos.z);
        veh.prevNode = nearest;
        veh.targetNode = this.pickNextRoadNode(nearest, targetPos);
      }
      if (veh.targetNode) {
        const dNode = Math.hypot(veh.targetNode.x - pos.x, veh.targetNode.z - pos.z);
        if (dNode < 4.8) {
          veh.prevNode = veh.targetNode;
          veh.targetNode = this.pickNextRoadNode(veh.targetNode, targetPos);
        }
        if (veh.targetNode) {
          aimX = veh.targetNode.x;
          aimZ = veh.targetNode.z;
        }
      }
    } else {
      veh.targetNode = null;
    }

    const aimYaw = Math.atan2(aimX - pos.x, aimZ - pos.z);
    const yawErr = wrapAngle(aimYaw - yaw);
    let steer = clamp(yawErr * 2.0, -1, 1);

    let desiredSpeed = distToPlayer < 24 ? 16.5 : 21.0;
    if (Math.abs(yawErr) > 0.75) {
      desiredSpeed = Math.min(desiredSpeed, 11.5);
    }

    // Stop cleanly near player to deploy or block
    if (distToPlayer < 7.8) {
      desiredSpeed = 0;
    } else if (distToPlayer < 15.0) {
      desiredSpeed = Math.min(desiredSpeed, ((distToPlayer - 7.8) / 7.2) * 14.0);
    }

    // Police cars ignore red lights, but avoid slamming into buildings/other cars
    const obsHit = this.detectForwardObstacle(veh, pos, fwdX, fwdZ, 9.0, []);
    if (obsHit.kind === 'world' && obsHit.distance < 5.5) {
      // Nudge steer away from wall if stuck
      if (Math.abs(veh.forwardSpeed) < 1.0) {
        veh.aiStuckTimer += dt;
        if (veh.aiStuckTimer > 1.3) {
          veh.aiStuckTimer = 0;
          veh.aiReverseTimer = 0.95;
          veh.aiReverseSteer = steer >= 0 ? -0.9 : 0.9;
          return;
        }
      }
    } else if (obsHit.kind === 'vehicle' && obsHit.distance < 4.5 && distToPlayer > 14) {
      desiredSpeed = Math.min(desiredSpeed, 4.0);
      steer = clamp(steer + (obsHit.sideBias >= 0 ? -0.45 : 0.45), -1, 1);
    } else {
      veh.aiStuckTimer = 0;
    }

    this.applyAiThrottleAndBrake(veh, desiredSpeed, steer);
  }

  private applyAiThrottleAndBrake(veh: VehicleInstance, desiredSpeed: number, steer: number): void {
    const fwd = veh.forwardSpeed;
    let throttle = 0;
    let handbrake = false;

    if (desiredSpeed <= 0.25) {
      if (fwd > 0.5) {
        throttle = -0.85;
      } else {
        throttle = 0;
        handbrake = true;
      }
    } else {
      const diff = desiredSpeed - fwd;
      if (diff > 0.4) {
        throttle = clamp(diff / 4.5, 0.2, 0.95);
      } else if (diff < -1.5) {
        throttle = clamp(diff / 6.0, -0.9, -0.15);
      } else {
        throttle = 0.1;
      }
    }

    veh.control.throttle = throttle;
    veh.control.steer = steer;
    veh.control.handbrake = handbrake;
  }

  private computeTrafficAimPoint(veh: VehicleInstance, pos: Vec3, target: RoadNode): { x: number; z: number } {
    const prev = veh.prevNode;
    if (prev && prev.kind === 'entry' && target.kind === 'exit' && prev.dir !== target.dir) {
      // Quadratic Bezier corner curve inside intersection (prev -> corner -> target)
      const p1x = prev.axis === 'NS' ? prev.x : target.x;
      const p1z = prev.axis === 'NS' ? target.z : prev.z;
      const totalChord = Math.max(2.0, Math.hypot(target.x - prev.x, target.z - prev.z));
      const dFromPrev = Math.hypot(pos.x - prev.x, pos.z - prev.z);
      const t = clamp(dFromPrev / totalChord + 0.32, 0.25, 1.0);
      const u = 1 - t;
      return {
        x: u * u * prev.x + 2 * u * t * p1x + t * t * target.x,
        z: u * u * prev.z + 2 * u * t * p1z + t * t * target.z,
      };
    }

    if (prev) {
      // Pure-pursuit along the straight lane line from prev -> target
      const segX = target.x - prev.x;
      const segZ = target.z - prev.z;
      const segLen = Math.hypot(segX, segZ);
      if (segLen > 1.0) {
        const ux = segX / segLen;
        const uz = segZ / segLen;
        const proj = clamp((pos.x - prev.x) * ux + (pos.z - prev.z) * uz + 5.8, 0, segLen);
        return {
          x: prev.x + ux * proj,
          z: prev.z + uz * proj,
        };
      }
    }

    return { x: target.x, z: target.z };
  }

  private pickNextRoadNode(from: RoadNode, biasToward: Vec3 | null): RoadNode | null {
    const ids = from.nextNodeIds;
    if (!ids || ids.length === 0) return null;
    if (ids.length === 1) {
      return this.cityLayout.roadNodeMap.get(ids[0]) ?? null;
    }

    if (biasToward) {
      let best: RoadNode | null = null;
      let bestScore = Infinity;
      for (const id of ids) {
        const cand = this.cityLayout.roadNodeMap.get(id);
        if (!cand) continue;
        // Look one hop ahead if this is an exit node inside an intersection
        const nextCand =
          cand.kind === 'exit' && cand.nextNodeIds.length > 0
            ? this.cityLayout.roadNodeMap.get(cand.nextNodeIds[0]) ?? cand
            : cand;
        const dist = Math.hypot(nextCand.x - biasToward.x, nextCand.z - biasToward.z);
        if (dist < bestScore) {
          bestScore = dist;
          best = cand;
        }
      }
      if (best) return best;
    }

    const chosenId = ids[Math.floor(Math.random() * ids.length)];
    return this.cityLayout.roadNodeMap.get(chosenId) ?? null;
  }

  private detectForwardObstacle(
    veh: VehicleInstance,
    pos: Vec3,
    fwdX: number,
    fwdZ: number,
    maxDist: number,
    externalObstacles: ReadonlyArray<ExternalObstacle>,
  ): { distance: number; kind: 'vehicle' | 'npc' | 'player' | 'world' | 'prop' | 'none'; sideBias: number } {
    let bestDist = maxDist;
    let bestKind: 'vehicle' | 'npc' | 'player' | 'world' | 'prop' | 'none' = 'none';
    let sideBias = 0;

    const leftX = fwdZ;
    const leftZ = -fwdX;
    const bumperDist = veh.spec.halfExtents.z + 0.25;
    const lateralSpread = veh.spec.halfExtents.x * 0.72;
    const rayY = pos.y + 0.15;

    for (const offset of [0, lateralSpread, -lateralSpread]) {
      const origin = {
        x: pos.x + fwdX * bumperDist + leftX * offset,
        y: rayY,
        z: pos.z + fwdZ * bumperDist + leftZ * offset,
      };
      const hit = this.physics.raycast(origin, { x: fwdX, y: 0, z: fwdZ }, maxDist, {
        collisionGroups: OBSTACLE_RAY_GROUPS,
        excludeRigidBody: veh.rigidBody,
      });
      if (hit && hit.distance < bestDist) {
        bestDist = hit.distance;
        bestKind = hit.entity?.entityType ?? 'world';
        sideBias = offset;
      }
    }

    // Analytical forward corridor check against other vehicles (prevents blind spots between rays)
    const corridorHalfWidth = veh.spec.halfExtents.x + 0.9;
    for (const other of this.vehicles.values()) {
      if (other.id === veh.id) continue;
      const ot = other.rigidBody.translation();
      const dx = ot.x - pos.x;
      const dz = ot.z - pos.z;
      const fwdProj = dx * fwdX + dz * fwdZ - bumperDist - other.spec.halfExtents.z;
      if (fwdProj <= 0 || fwdProj >= bestDist) continue;
      const latProj = Math.abs(dx * leftX + dz * leftZ);
      if (latProj < corridorHalfWidth) {
        bestDist = fwdProj;
        bestKind = 'vehicle';
        sideBias = dx * leftX + dz * leftZ;
      }
    }

    // External dynamic pedestrians / player obstacle list
    for (const obs of externalObstacles) {
      const dx = obs.x - pos.x;
      const dz = obs.z - pos.z;
      const fwdProj = dx * fwdX + dz * fwdZ - bumperDist - obs.radius;
      if (fwdProj <= -0.5 || fwdProj >= bestDist) continue;
      const latProj = Math.abs(dx * leftX + dz * leftZ);
      if (latProj < veh.spec.halfExtents.x + obs.radius + 0.45) {
        bestDist = Math.max(0, fwdProj);
        bestKind = 'npc';
        sideBias = dx * leftX + dz * leftZ;
      }
    }

    return { distance: bestDist, kind: bestKind, sideBias };
  }

  private readonly handleCollision = (
    h1: number,
    h2: number,
    started: boolean,
    meta1: EntityMetadata | undefined,
    meta2: EntityMetadata | undefined,
  ): void => {
    if (!started) return;

    const isVeh1 = meta1?.entityType === 'vehicle';
    const isVeh2 = meta2?.entityType === 'vehicle';
    if (!isVeh1 && !isVeh2) return;

    const pairKey = h1 < h2 ? `${h1}_${h2}` : `${h2}_${h1}`;
    const lastTime = this.impactCooldowns.get(pairKey) ?? -10;
    if (this.simTimeSec - lastTime < 0.25) return;

    const veh1 = isVeh1 && meta1 ? this.vehicles.get(meta1.entityId) : undefined;
    const veh2 = isVeh2 && meta2 ? this.vehicles.get(meta2.entityId) : undefined;

    if (veh1 && veh2) {
      const relSpeed = this.tmpVecA.subVectors(veh1.preStepVel, veh2.preStepVel).length();
      if (relSpeed < 4.5) return;

      this.impactCooldowns.set(pairKey, this.simTimeSec);
      const t1 = veh1.rigidBody.translation();
      const t2 = veh2.rigidBody.translation();
      const pos: Vec3 = { x: (t1.x + t2.x) * 0.5, y: (t1.y + t2.y) * 0.5, z: (t1.z + t2.z) * 0.5 };

      this.callbacks.onVehicleImpact?.({
        position: pos,
        speedDelta: relSpeed,
        entityA: meta1 ?? null,
        entityB: meta2 ?? null,
      });

      if (relSpeed > 9.5) {
        const dmg = (relSpeed - 9.5) * 1.8;
        this.applyDamage(veh1.id, dmg, pos, 'collision');
        this.applyDamage(veh2.id, dmg, pos, 'collision');
      }
      return;
    }

    const veh = veh1 ?? veh2;
    const otherMeta = veh1 ? meta2 : meta1;
    if (!veh) return;

    const t = veh.rigidBody.translation();
    const curVel = veh.rigidBody.linvel();
    const preSpeed = Math.hypot(veh.preStepVel.x, veh.preStepVel.z);
    const deltaVel = Math.hypot(
      veh.preStepVel.x - curVel.x,
      veh.preStepVel.y - curVel.y,
      veh.preStepVel.z - curVel.z,
    );

    // Ignore normal ground driving & gentle curb contacts
    if (otherMeta?.entityType === 'world' && otherMeta.subType === 'ground' && deltaVel < 14.0) {
      return;
    }

    const isLivingTarget = otherMeta?.entityType === 'npc' || otherMeta?.entityType === 'player';
    const impactSpeed = isLivingTarget ? preSpeed : otherMeta?.entityType === 'prop' ? Math.max(preSpeed, deltaVel) : deltaVel;

    const minEventSpeed = isLivingTarget ? 3.5 : otherMeta?.entityType === 'prop' ? 4.2 : 5.2;
    if (impactSpeed < minEventSpeed) return;

    this.impactCooldowns.set(pairKey, this.simTimeSec);
    this.callbacks.onVehicleImpact?.({
      position: { x: t.x, y: t.y, z: t.z },
      speedDelta: impactSpeed,
      entityA: meta1 ?? null,
      entityB: meta2 ?? null,
    });

    if (otherMeta?.entityType === 'world' && deltaVel > 9.5) {
      this.applyDamage(veh.id, (deltaVel - 9.5) * 2.0, t, 'collision');
    } else if (otherMeta?.entityType === 'prop' && impactSpeed > 12.5) {
      this.applyDamage(veh.id, (impactSpeed - 12.5) * 0.65, t, 'collision');
    }
  };

  private computeEntryPoints(veh: VehicleInstance): { left: Vec3; right: Vec3 } {
    const t = veh.rigidBody.translation();
    const leftDir = this.getBasisLeft(veh.rigidBody);
    const offset = veh.spec.halfExtents.x + 1.1;
    const doorY = Math.max(0.05, t.y - veh.spec.halfExtents.y + 0.1);
    return {
      left: {
        x: t.x + leftDir.x * offset,
        y: doorY,
        z: t.z + leftDir.z * offset,
      },
      right: {
        x: t.x - leftDir.x * offset,
        y: doorY,
        z: t.z - leftDir.z * offset,
      },
    };
  }

  private isPointClearFromCenter(veh: VehicleInstance, point: Vec3): boolean {
    const t = veh.rigidBody.translation();
    const origin = { x: t.x, y: t.y + 0.25, z: t.z };
    const dir = { x: point.x - origin.x, y: 0, z: point.z - origin.z };
    const dist = Math.hypot(dir.x, dir.z);
    if (dist < 0.05) return true;
    const hit = this.physics.raycast(origin, dir, dist + 0.35, {
      collisionGroups: CollisionGroups.CAMERA_RAY,
      excludeRigidBody: veh.rigidBody,
    });
    return hit === null;
  }

  private snapExitPointToGround(pos: Vec3): Vec3 {
    const hit = this.physics.raycast(
      { x: pos.x, y: pos.y + 1.8, z: pos.z },
      { x: 0, y: -1, z: 0 },
      4.5,
      { collisionGroups: CollisionGroups.CAMERA_RAY },
    );
    return {
      x: pos.x,
      y: hit ? hit.point.y + 0.05 : Math.max(0.05, pos.y),
      z: pos.z,
    };
  }

  private computeYawFromBody(body: RAPIER.RigidBody): number {
    const fwd = this.getBasisForward(body);
    return Math.atan2(fwd.x, fwd.z);
  }

  private getBasisLeft(body: RAPIER.RigidBody): Vec3 {
    const r = body.rotation();
    this.tmpQuat.set(r.x, r.y, r.z, r.w);
    this.tmpVecA.set(1, 0, 0).applyQuaternion(this.tmpQuat).normalize();
    return { x: this.tmpVecA.x, y: this.tmpVecA.y, z: this.tmpVecA.z };
  }

  private getBasisUp(body: RAPIER.RigidBody): Vec3 {
    const r = body.rotation();
    this.tmpQuat.set(r.x, r.y, r.z, r.w);
    this.tmpVecA.set(0, 1, 0).applyQuaternion(this.tmpQuat).normalize();
    return { x: this.tmpVecA.x, y: this.tmpVecA.y, z: this.tmpVecA.z };
  }

  private getBasisForward(body: RAPIER.RigidBody): Vec3 {
    const r = body.rotation();
    this.tmpQuat.set(r.x, r.y, r.z, r.w);
    this.tmpVecA.set(0, 0, 1).applyQuaternion(this.tmpQuat).normalize();
    return { x: this.tmpVecA.x, y: this.tmpVecA.y, z: this.tmpVecA.z };
  }

  private toVehicleInfo(veh: VehicleInstance): VehicleInfo {
    const t = veh.rigidBody.translation();
    const r = veh.rigidBody.rotation();
    const v = veh.rigidBody.linvel();
    const { left, right } = this.computeEntryPoints(veh);
    const quat: Quat = { x: r.x, y: r.y, z: r.z, w: r.w };

    return {
      id: veh.id,
      type: veh.type,
      name: veh.spec.name,
      labelZh: veh.spec.labelZh,
      position: { x: t.x, y: t.y, z: t.z },
      quaternion: quat,
      yaw: veh.yaw,
      velocity: { x: v.x, y: v.y, z: v.z },
      speedKmh: veh.speedKmh,
      health: veh.health,
      maxHealth: veh.maxHealth,
      driver: veh.driver,
      sirenActive: veh.sirenActive,
      headlightsOn: veh.headlightsOn,
      isDestroyed: veh.isDestroyed,
      isDrifting: veh.isDrifting,
      entryPointLeft: left,
      entryPointRight: right,
    };
  }

  getPlayerVehicle(): VehicleInfo | null {
    if (!this.playerVehicleId) return null;
    return this.getVehicle(this.playerVehicleId);
  }

  getVehicle(id: string): VehicleInfo | null {
    const veh = this.vehicles.get(id);
    return veh ? this.toVehicleInfo(veh) : null;
  }

  getAllVehicles(): VehicleInfo[] {
    const list: VehicleInfo[] = [];
    for (const veh of this.vehicles.values()) {
      list.push(this.toVehicleInfo(veh));
    }
    return list;
  }

  getVehicleSpeedKmh(id: string): number {
    return this.vehicles.get(id)?.speedKmh ?? 0;
  }

  getMinimapEntities(): MinimapEntity[] {
    const items: MinimapEntity[] = [];
    for (const veh of this.vehicles.values()) {
      if (veh.isDestroyed) continue;
      const t = veh.rigidBody.translation();
      items.push({
        id: veh.id,
        type: veh.type === 'police' ? 'police_car' : 'vehicle',
        x: t.x,
        z: t.z,
        yaw: veh.yaw,
        alert: veh.sirenActive,
      });
    }
    return items;
  }

  getAudioState(listenerPos?: Vec3): VehicleAudioState {
    const playerVeh = this.playerVehicleId ? this.vehicles.get(this.playerVehicleId) ?? null : null;
    let nearestSirenDist = Infinity;
    let anySirenActive = false;

    for (const veh of this.vehicles.values()) {
      if (!veh.sirenActive || veh.isDestroyed) continue;
      anySirenActive = true;
      if (listenerPos) {
        const t = veh.rigidBody.translation();
        const d = Math.hypot(t.x - listenerPos.x, t.z - listenerPos.z);
        if (d < nearestSirenDist) nearestSirenDist = d;
      }
    }

    return {
      inVehicle: playerVeh !== null,
      speedKmh: playerVeh?.speedKmh ?? 0,
      throttle: playerVeh ? Math.abs(playerVeh.control.throttle) : 0,
      isDrifting: playerVeh?.isDrifting ?? false,
      nearestSirenDist,
      anySirenActive,
    };
  }

  reset(): void {
    const ids = Array.from(this.vehicles.keys());
    for (const id of ids) {
      this.removeVehicle(id);
    }
    this.particles.clear();
    this.impactCooldowns.clear();
    this.recentDetonations.clear();
    this.playerVehicleId = null;
    this.policePursuitTarget = null;
    this.spawnInitialVehicles();
  }

  dispose(): void {
    if (this.unsubCollision) {
      this.unsubCollision();
      this.unsubCollision = null;
    }
    const ids = Array.from(this.vehicles.keys());
    for (const id of ids) {
      this.removeVehicle(id);
    }
    this.particles.dispose();
    this.rootGroup.removeFromParent();
  }
}
