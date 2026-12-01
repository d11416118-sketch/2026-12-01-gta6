import * as THREE from 'three';
import { PhysicsWorld, RAPIER } from '../core/PhysicsWorld';
import {
  CollisionGroup,
  CollisionGroups,
  ExplosionEvent,
  MinimapEntity,
  NpcInfo,
  NpcKind,
  NpcState,
  PickupDropEvent,
  SubsystemCallbacks,
  Vec3,
  VehicleInfo,
  WeaponHitEvent,
  makeCollisionGroups,
} from '../types';
import { CityLayout, SidewalkNode } from '../world/CityLayout';

export interface NpcUpdateContext {
  playerAlive?: boolean;
  playerVelocity?: Vec3;
  playerVehicleId?: string | null;
  vehicles?: readonly VehicleInfo[];
  wantedLevel?: number;
  lastKnownPlayerPos?: Vec3 | null;
  onVehicleDamaged?: (vehicleId: string, amount: number, point: Vec3) => void;
}

interface CivilianPalette {
  shirt: string;
  pants: string;
  skin: string;
  hair: string;
  hairStyle: 'short' | 'cap' | 'bob';
}

const CIVILIAN_PALETTES: readonly CivilianPalette[] = [
  { shirt: '#e76f51', pants: '#264653', skin: '#f1c27d', hair: '#2b2118', hairStyle: 'short' },
  { shirt: '#2a9d8f', pants: '#1d3557', skin: '#e0ac69', hair: '#3d2b1f', hairStyle: 'bob' },
  { shirt: '#e9c46a', pants: '#343a40', skin: '#c68642', hair: '#181818', hairStyle: 'cap' },
  { shirt: '#f4f1de', pants: '#3d5a80', skin: '#ffdbac', hair: '#6c4f3d', hairStyle: 'short' },
  { shirt: '#9b5de5', pants: '#2b2d42', skin: '#8d5524', hair: '#141414', hairStyle: 'bob' },
  { shirt: '#4ea8de', pants: '#6c757d', skin: '#f1c27d', hair: '#8d5b4c', hairStyle: 'cap' },
  { shirt: '#ef476f', pants: '#212529', skin: '#e0ac69', hair: '#241c18', hairStyle: 'bob' },
  { shirt: '#52b788', pants: '#495057', skin: '#c68642', hair: '#1f1a17', hairStyle: 'short' },
  { shirt: '#f77f00', pants: '#2b2d42', skin: '#ffdbac', hair: '#b5651d', hairStyle: 'cap' },
  { shirt: '#ced4da', pants: '#3d405b', skin: '#8d5524', hair: '#191919', hairStyle: 'short' },
];

const POLICE_COLORS = {
  shirt: '#182b49',
  pants: '#101d33',
  belt: '#161618',
  badge: '#ffd166',
  skin: '#f1c27d',
  cap: '#13223b',
  visor: '#0b0d12',
  shoe: '#14171c',
  gun: '#262b33',
};

const NPC_CAPSULE_HALF_HEIGHT = 0.50;
const NPC_CAPSULE_RADIUS = 0.30;
const NPC_COLLIDER_CENTER_OFFSET = NPC_CAPSULE_HALF_HEIGHT + NPC_CAPSULE_RADIUS; // 0.80m
const NPC_COLLISION_KNOCKDOWN = makeCollisionGroups(CollisionGroup.NPC, CollisionGroup.WORLD);
const NPC_COLLISION_DEAD = makeCollisionGroups(CollisionGroup.NONE, CollisionGroup.WORLD);

const TARGET_CIVILIAN_COUNT = 24;
const BASE_PATROL_POLICE_COUNT = 3;

interface NpcVisualRig {
  root: THREE.Group;
  pelvis: THREE.Group;
  torso: THREE.Group;
  head: THREE.Group;
  leftArm: THREE.Group;
  rightArm: THREE.Group;
  leftLeg: THREE.Group;
  rightLeg: THREE.Group;
  gunGroup: THREE.Group | null;
  muzzleFlash: THREE.Mesh | null;
}

interface NpcRecord {
  id: string;
  kind: NpcKind;
  state: NpcState;
  rigidBody: RAPIER.RigidBody;
  collider: RAPIER.Collider;
  rig: NpcVisualRig;
  yaw: number;
  health: number;
  maxHealth: number;
  walkSpeed: number;
  runSpeed: number;
  animPhase: number;
  currentNodeId: string;
  prevNodeId: string | null;
  targetNodeId: string | null;
  waitTimer: number;
  crossEdge: { crossAxis: 'NS' | 'EW'; intersectionIndex: number } | null;
  dangerOrigin: Vec3;
  fleeTimer: number;
  knockdownTimer: number;
  fallProgress: number;
  fallSign: number;
  fallRoll: number;
  deadTimer: number;
  muzzleFlashTimer: number;
  fireCooldown: number;
  recoilTimer: number;
  impactCooldown: number;
  alerted: boolean;
  isExtraPolice: boolean;
  pathNodes: string[];
  pathRefreshTimer: number;
  stuckTimer: number;
  lastProgressPos: Vec3;
  hitFlashTimer: number;
  dropAwarded: boolean;
}

interface TracerEffect {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  age: number;
  maxAge: number;
}

interface HitBurstEffect {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  velocity: Vec3;
  age: number;
  maxAge: number;
}

interface CashPickupRecord {
  id: string;
  amount: number;
  position: Vec3;
  group: THREE.Group;
  age: number;
  maxAge: number;
}

export class NpcSystem {
  private readonly scene: THREE.Scene;
  private readonly physics: PhysicsWorld;
  private readonly cityLayout: CityLayout;
  private readonly callbacks: SubsystemCallbacks;

  private readonly npcs = new Map<string, NpcRecord>();
  private readonly tracers: TracerEffect[] = [];
  private readonly hitBursts: HitBurstEffect[] = [];
  private readonly pickups: CashPickupRecord[] = [];

  private readonly sharedGeometries: THREE.BufferGeometry[] = [];
  private readonly materialCache = new Map<string, THREE.MeshStandardMaterial>();
  private readonly muzzleFlashMat: THREE.MeshBasicMaterial;
  private readonly tracerGeo: THREE.CylinderGeometry;
  private readonly burstGeo: THREE.BoxGeometry;
  private readonly pickupBillGeo: THREE.BoxGeometry;
  private readonly pickupBandGeo: THREE.BoxGeometry;
  private readonly pickupRingGeo: THREE.RingGeometry;

  private readonly partGeos: {
    torso: THREE.BoxGeometry;
    belt: THREE.BoxGeometry;
    badge: THREE.BoxGeometry;
    head: THREE.BoxGeometry;
    eye: THREE.BoxGeometry;
    hairShort: THREE.BoxGeometry;
    hairBob: THREE.BoxGeometry;
    capCrown: THREE.BoxGeometry;
    capVisor: THREE.BoxGeometry;
    emblem: THREE.BoxGeometry;
    sleeve: THREE.BoxGeometry;
    forearm: THREE.BoxGeometry;
    leg: THREE.BoxGeometry;
    shoe: THREE.BoxGeometry;
    gunBody: THREE.BoxGeometry;
    gunGrip: THREE.BoxGeometry;
    muzzleFlash: THREE.SphereGeometry;
  };

  private unsubscribeCollision: (() => void) | null = null;
  private latestVehicles: readonly VehicleInfo[] = [];
  private latestPlayerVehicleId: string | null = null;
  private latestWantedLevel = 0;
  private latestLastKnownPos: Vec3 | null = null;
  private respawnCheckTimer = 0;
  private nextSpawnUid = 1;
  private simTime = 0;

  constructor(
    scene: THREE.Scene,
    physics: PhysicsWorld,
    cityLayout: CityLayout,
    callbacks: SubsystemCallbacks = {},
    autoSpawn = true,
  ) {
    this.scene = scene;
    this.physics = physics;
    this.cityLayout = cityLayout;
    this.callbacks = callbacks;

    this.partGeos = {
      torso: this.trackGeo(new THREE.BoxGeometry(0.40, 0.50, 0.22)),
      belt: this.trackGeo(new THREE.BoxGeometry(0.42, 0.08, 0.24)),
      badge: this.trackGeo(new THREE.BoxGeometry(0.065, 0.075, 0.03)),
      head: this.trackGeo(new THREE.BoxGeometry(0.26, 0.27, 0.26)),
      eye: this.trackGeo(new THREE.BoxGeometry(0.04, 0.035, 0.025)),
      hairShort: this.trackGeo(new THREE.BoxGeometry(0.28, 0.11, 0.28)),
      hairBob: this.trackGeo(new THREE.BoxGeometry(0.29, 0.22, 0.28)),
      capCrown: this.trackGeo(new THREE.BoxGeometry(0.28, 0.10, 0.28)),
      capVisor: this.trackGeo(new THREE.BoxGeometry(0.26, 0.03, 0.15)),
      emblem: this.trackGeo(new THREE.BoxGeometry(0.055, 0.055, 0.025)),
      sleeve: this.trackGeo(new THREE.BoxGeometry(0.13, 0.24, 0.14)),
      forearm: this.trackGeo(new THREE.BoxGeometry(0.11, 0.25, 0.12)),
      leg: this.trackGeo(new THREE.BoxGeometry(0.15, 0.66, 0.16)),
      shoe: this.trackGeo(new THREE.BoxGeometry(0.16, 0.12, 0.23)),
      gunBody: this.trackGeo(new THREE.BoxGeometry(0.055, 0.07, 0.22)),
      gunGrip: this.trackGeo(new THREE.BoxGeometry(0.05, 0.10, 0.07)),
      muzzleFlash: this.trackGeo(new THREE.SphereGeometry(0.08, 6, 6)),
    };

    this.tracerGeo = this.trackGeo(new THREE.CylinderGeometry(0.022, 0.022, 1, 5));
    this.tracerGeo.rotateX(Math.PI / 2);
    this.burstGeo = this.trackGeo(new THREE.BoxGeometry(0.08, 0.08, 0.08));
    this.pickupBillGeo = this.trackGeo(new THREE.BoxGeometry(0.46, 0.14, 0.26));
    this.pickupBandGeo = this.trackGeo(new THREE.BoxGeometry(0.14, 0.16, 0.28));
    this.pickupRingGeo = this.trackGeo(new THREE.RingGeometry(0.32, 0.48, 20));
    this.pickupRingGeo.rotateX(-Math.PI / 2);
    this.muzzleFlashMat = new THREE.MeshBasicMaterial({ color: '#ffea70' });

    this.unsubscribeCollision = this.physics.onCollision((h1, h2, started, meta1, meta2) => {
      if (!started || !meta1 || !meta2) return;
      if (meta1.entityType === 'npc' && meta2.entityType === 'vehicle') {
        this.handleVehiclePhysicsCollision(meta1.entityId, meta2.entityId, h2);
      } else if (meta2.entityType === 'npc' && meta1.entityType === 'vehicle') {
        this.handleVehiclePhysicsCollision(meta2.entityId, meta1.entityId, h1);
      }
    });

    if (autoSpawn) {
      this.spawnInitialNpcs();
    }
  }

  private trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.sharedGeometries.push(geo);
    return geo;
  }

  private getMaterial(color: string, roughness = 0.78, metalness = 0.05): THREE.MeshStandardMaterial {
    const key = `${color}|${roughness}|${metalness}`;
    let mat = this.materialCache.get(key);
    if (!mat) {
      mat = new THREE.MeshStandardMaterial({ color, roughness, metalness });
      this.materialCache.set(key, mat);
    }
    return mat;
  }

  spawnInitialNpcs(): void {
    this.clearAllEntities();
    for (const spawn of this.cityLayout.npcSpawns) {
      this.createNpc(spawn.id, spawn.kind, spawn.position, spawn.yaw, spawn.nodeId, false, false);
    }
  }

  reset(): void {
    this.latestVehicles = [];
    this.latestPlayerVehicleId = null;
    this.latestWantedLevel = 0;
    this.latestLastKnownPos = null;
    this.respawnCheckTimer = 0;
    this.spawnInitialNpcs();
  }

  private clearAllEntities(): void {
    for (const npc of this.npcs.values()) {
      this.scene.remove(npc.rig.root);
      this.physics.removeRigidBody(npc.rigidBody);
    }
    this.npcs.clear();

    for (const t of this.tracers) {
      this.scene.remove(t.mesh);
      t.material.dispose();
    }
    this.tracers.length = 0;

    for (const b of this.hitBursts) {
      this.scene.remove(b.mesh);
      b.material.dispose();
    }
    this.hitBursts.length = 0;

    for (const p of this.pickups) {
      this.scene.remove(p.group);
    }
    this.pickups.length = 0;
  }

  private createNpc(
    id: string,
    kind: NpcKind,
    position: Vec3,
    yaw: number,
    nodeId: string,
    alerted: boolean,
    isExtraPolice: boolean,
  ): NpcRecord {
    const groundY = this.getGroundHeightAt(position.x, position.z);
    const feetY = Math.max(position.y, groundY);
    const centerY = feetY + NPC_COLLIDER_CENTER_OFFSET;

    const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
      .setTranslation(position.x, centerY, position.z)
      .setLinearDamping(0.25)
      .setAngularDamping(1.0)
      .setCanSleep(false);

    const rigidBody = this.physics.world.createRigidBody(bodyDesc);
    rigidBody.setEnabledRotations(false, false, false, true);

    const colDesc = RAPIER.ColliderDesc.capsule(NPC_CAPSULE_HALF_HEIGHT, NPC_CAPSULE_RADIUS)
      .setMass(kind === 'police' ? 80 : 72)
      .setFriction(0.05)
      .setRestitution(0.05)
      .setCollisionGroups(CollisionGroups.NPC)
      .setActiveEvents(RAPIER.ActiveEvents.COLLISION_EVENTS);

    const collider = this.physics.world.createCollider(colDesc, rigidBody);
    this.physics.registerCollider(collider, {
      entityType: 'npc',
      entityId: id,
      subType: kind,
    });

    const rig = this.buildCharacterRig(kind, this.hashString(id));
    rig.root.position.set(position.x, feetY, position.z);
    rig.root.rotation.y = yaw;
    this.scene.add(rig.root);

    const startNode = this.cityLayout.sidewalkNodeMap.get(nodeId) ?? this.cityLayout.nearestSidewalkNode(position.x, position.z);
    const maxHealth = kind === 'police' ? 100 : 55;

    const record: NpcRecord = {
      id,
      kind,
      state: alerted && kind === 'police' ? 'chase' : 'walk',
      rigidBody,
      collider,
      rig,
      yaw,
      health: maxHealth,
      maxHealth,
      walkSpeed: kind === 'police' ? 2.0 : 1.55 + (this.hashString(id + '_spd') % 10) * 0.04,
      runSpeed: kind === 'police' ? 5.25 : 5.35 + (this.hashString(id + '_run') % 8) * 0.08,
      animPhase: (this.hashString(id) % 100) * 0.06,
      currentNodeId: startNode.id,
      prevNodeId: null,
      targetNodeId: null,
      waitTimer: 0,
      crossEdge: null,
      dangerOrigin: { x: position.x, y: feetY, z: position.z },
      fleeTimer: 0,
      knockdownTimer: 0,
      fallProgress: 0,
      fallSign: -1,
      fallRoll: 0,
      deadTimer: 0,
      muzzleFlashTimer: 0,
      fireCooldown: 0.45,
      recoilTimer: 0,
      impactCooldown: 0,
      alerted,
      isExtraPolice,
      pathNodes: [],
      pathRefreshTimer: 0,
      stuckTimer: 0,
      lastProgressPos: { x: position.x, y: feetY, z: position.z },
      hitFlashTimer: 0,
      dropAwarded: false,
    };

    if (record.state === 'walk') {
      this.pickNextSidewalkTarget(record, this.simTime);
    }

    this.npcs.set(id, record);
    return record;
  }

  private buildCharacterRig(kind: NpcKind, seedHash: number): NpcVisualRig {
    const root = new THREE.Group();
    const pelvis = new THREE.Group();
    pelvis.position.set(0, 0.84, 0);
    root.add(pelvis);

    const torso = new THREE.Group();
    torso.position.set(0, 0.04, 0);
    pelvis.add(torso);

    const pal = CIVILIAN_PALETTES[seedHash % CIVILIAN_PALETTES.length];
    const shirtColor = kind === 'police' ? POLICE_COLORS.shirt : pal.shirt;
    const pantsColor = kind === 'police' ? POLICE_COLORS.pants : pal.pants;
    const skinColor = kind === 'police' ? POLICE_COLORS.skin : pal.skin;

    const shirtMat = this.getMaterial(shirtColor, 0.78);
    const pantsMat = this.getMaterial(pantsColor, 0.82);
    const skinMat = this.getMaterial(skinColor, 0.72);
    const darkMat = this.getMaterial('#1b1f26', 0.75);
    const shoeMat = this.getMaterial(POLICE_COLORS.shoe, 0.85);

    const torsoMesh = new THREE.Mesh(this.partGeos.torso, shirtMat);
    torsoMesh.position.set(0, 0.25, 0);
    torsoMesh.castShadow = true;
    torsoMesh.receiveShadow = true;
    torso.add(torsoMesh);

    if (kind === 'police') {
      const beltMesh = new THREE.Mesh(this.partGeos.belt, this.getMaterial(POLICE_COLORS.belt, 0.6));
      beltMesh.position.set(0, 0.04, 0);
      torso.add(beltMesh);

      const badgeMesh = new THREE.Mesh(
        this.partGeos.badge,
        this.getMaterial(POLICE_COLORS.badge, 0.3, 0.75),
      );
      badgeMesh.position.set(0.11, 0.35, 0.115);
      torso.add(badgeMesh);
    }

    const head = new THREE.Group();
    head.position.set(0, 0.54, 0);
    torso.add(head);

    const headMesh = new THREE.Mesh(this.partGeos.head, skinMat);
    headMesh.position.set(0, 0.135, 0);
    headMesh.castShadow = true;
    head.add(headMesh);

    const eyeL = new THREE.Mesh(this.partGeos.eye, darkMat);
    eyeL.position.set(0.055, 0.155, 0.13);
    const eyeR = new THREE.Mesh(this.partGeos.eye, darkMat);
    eyeR.position.set(-0.055, 0.155, 0.13);
    head.add(eyeL, eyeR);

    if (kind === 'police') {
      const capCrown = new THREE.Mesh(this.partGeos.capCrown, this.getMaterial(POLICE_COLORS.cap, 0.7));
      capCrown.position.set(0, 0.28, 0);
      capCrown.castShadow = true;
      const capVisor = new THREE.Mesh(this.partGeos.capVisor, this.getMaterial(POLICE_COLORS.visor, 0.35, 0.2));
      capVisor.position.set(0, 0.235, 0.135);
      const emblem = new THREE.Mesh(this.partGeos.emblem, this.getMaterial(POLICE_COLORS.badge, 0.3, 0.75));
      emblem.position.set(0, 0.29, 0.145);
      head.add(capCrown, capVisor, emblem);
    } else {
      const hairMat = this.getMaterial(pal.hair, 0.85);
      if (pal.hairStyle === 'cap') {
        const capColors = ['#d62828', '#1d3557', '#2a9d8f', '#f77f00', '#343a40'];
        const capMat = this.getMaterial(capColors[seedHash % capColors.length], 0.75);
        const crown = new THREE.Mesh(this.partGeos.capCrown, capMat);
        crown.position.set(0, 0.275, 0);
        const visor = new THREE.Mesh(this.partGeos.capVisor, capMat);
        visor.position.set(0, 0.235, 0.135);
        head.add(crown, visor);
      } else if (pal.hairStyle === 'bob') {
        const hair = new THREE.Mesh(this.partGeos.hairBob, hairMat);
        hair.position.set(0, 0.21, -0.02);
        head.add(hair);
      } else {
        const hair = new THREE.Mesh(this.partGeos.hairShort, hairMat);
        hair.position.set(0, 0.265, -0.01);
        head.add(hair);
      }
    }

    const leftArm = new THREE.Group();
    leftArm.position.set(0.275, 0.46, 0);
    torso.add(leftArm);
    const lSleeve = new THREE.Mesh(this.partGeos.sleeve, shirtMat);
    lSleeve.position.set(0, -0.11, 0);
    lSleeve.castShadow = true;
    const lForearm = new THREE.Mesh(
      this.partGeos.forearm,
      kind === 'police' ? shirtMat : skinMat,
    );
    lForearm.position.set(0, -0.32, 0);
    lForearm.castShadow = true;
    leftArm.add(lSleeve, lForearm);

    const rightArm = new THREE.Group();
    rightArm.position.set(-0.275, 0.46, 0);
    torso.add(rightArm);
    const rSleeve = new THREE.Mesh(this.partGeos.sleeve, shirtMat);
    rSleeve.position.set(0, -0.11, 0);
    rSleeve.castShadow = true;
    const rForearm = new THREE.Mesh(
      this.partGeos.forearm,
      kind === 'police' ? shirtMat : skinMat,
    );
    rForearm.position.set(0, -0.32, 0);
    rForearm.castShadow = true;
    rightArm.add(rSleeve, rForearm);

    let gunGroup: THREE.Group | null = null;
    let muzzleFlash: THREE.Mesh | null = null;
    if (kind === 'police') {
      gunGroup = new THREE.Group();
      gunGroup.position.set(0, -0.43, 0.08);
      gunGroup.rotation.x = Math.PI / 2;
      const gunMat = this.getMaterial(POLICE_COLORS.gun, 0.4, 0.6);
      const slide = new THREE.Mesh(this.partGeos.gunBody, gunMat);
      slide.position.set(0, 0.03, 0.06);
      const grip = new THREE.Mesh(this.partGeos.gunGrip, gunMat);
      grip.position.set(0, -0.03, 0.0);
      gunGroup.add(slide, grip);

      muzzleFlash = new THREE.Mesh(this.partGeos.muzzleFlash, this.muzzleFlashMat);
      muzzleFlash.position.set(0, 0.035, 0.21);
      muzzleFlash.visible = false;
      gunGroup.add(muzzleFlash);
      gunGroup.visible = false;
      rightArm.add(gunGroup);
    }

    const leftLeg = new THREE.Group();
    leftLeg.position.set(0.105, 0, 0);
    pelvis.add(leftLeg);
    const lLegMesh = new THREE.Mesh(this.partGeos.leg, pantsMat);
    lLegMesh.position.set(0, -0.33, 0);
    lLegMesh.castShadow = true;
    const lShoe = new THREE.Mesh(this.partGeos.shoe, shoeMat);
    lShoe.position.set(0, -0.70, 0.035);
    leftLeg.add(lLegMesh, lShoe);

    const rightLeg = new THREE.Group();
    rightLeg.position.set(-0.105, 0, 0);
    pelvis.add(rightLeg);
    const rLegMesh = new THREE.Mesh(this.partGeos.leg, pantsMat);
    rLegMesh.position.set(0, -0.33, 0);
    rLegMesh.castShadow = true;
    const rShoe = new THREE.Mesh(this.partGeos.shoe, shoeMat);
    rShoe.position.set(0, -0.70, 0.035);
    rightLeg.add(rLegMesh, rShoe);

    return {
      root,
      pelvis,
      torso,
      head,
      leftArm,
      rightArm,
      leftLeg,
      rightLeg,
      gunGroup,
      muzzleFlash,
    };
  }

  /**
   * Main per-frame AI, movement, combat, visual animation, pickup, and respawn update.
   */
  update(
    dt: number,
    simTimeSec: number,
    playerPos: Vec3,
    context: NpcUpdateContext = {},
  ): void {
    const clampedDt = Math.min(Math.max(dt, 0), 0.1);
    this.simTime = simTimeSec;
    this.latestVehicles = context.vehicles ?? [];
    this.latestPlayerVehicleId = context.playerVehicleId ?? null;
    if (context.wantedLevel !== undefined) {
      this.latestWantedLevel = context.wantedLevel;
    }
    if (context.lastKnownPlayerPos !== undefined) {
      this.latestLastKnownPos = context.lastKnownPlayerPos;
    }

    const playerAlive = context.playerAlive ?? true;
    const wantedLevel = context.wantedLevel ?? this.latestWantedLevel;
    const toRemove: string[] = [];

    for (const npc of this.npcs.values()) {
      if (!npc.rigidBody.isValid()) {
        toRemove.push(npc.id);
        continue;
      }

      if (npc.impactCooldown > 0) npc.impactCooldown = Math.max(0, npc.impactCooldown - clampedDt);
      if (npc.recoilTimer > 0) npc.recoilTimer = Math.max(0, npc.recoilTimer - clampedDt);
      if (npc.hitFlashTimer > 0) npc.hitFlashTimer = Math.max(0, npc.hitFlashTimer - clampedDt);
      if (npc.muzzleFlashTimer > 0) {
        npc.muzzleFlashTimer = Math.max(0, npc.muzzleFlashTimer - clampedDt);
        if (npc.rig.muzzleFlash) {
          npc.rig.muzzleFlash.visible = npc.muzzleFlashTimer > 0;
        }
      }

      const bodyPos = npc.rigidBody.translation();
      const feetY = bodyPos.y - NPC_COLLIDER_CENTER_OFFSET;
      const curPos: Vec3 = { x: bodyPos.x, y: feetY, z: bodyPos.z };

      // Check close fast-moving vehicles as safety net for high-speed sweeps
      if (npc.state !== 'dead' && npc.state !== 'knockdown' && npc.impactCooldown <= 0) {
        this.checkVehicleProximityHazard(npc, curPos, clampedDt);
      }

      if (npc.state === 'dead') {
        npc.deadTimer += clampedDt;
        npc.fallProgress = Math.min(1, npc.fallProgress + clampedDt * 4.2);
        this.dampenFallVelocity(npc, clampedDt);
        this.syncVisualRig(npc, curPos, 0, clampedDt);

        if (npc.deadTimer >= 7.0) {
          const distToPlayer = Math.hypot(curPos.x - playerPos.x, curPos.z - playerPos.z);
          if (npc.deadTimer >= 9.0 || distToPlayer > 28) {
            toRemove.push(npc.id);
          }
        }
        continue;
      }

      if (npc.state === 'knockdown') {
        npc.knockdownTimer -= clampedDt;
        npc.fallProgress = Math.min(1, npc.fallProgress + clampedDt * 4.5);
        this.dampenFallVelocity(npc, clampedDt);

        if (npc.knockdownTimer <= 0 && npc.health > 0) {
          // Ensure no vehicle is directly parked on top before standing up
          if (!this.isBlockedByVehicle(curPos.x, curPos.z, 1.5)) {
            npc.collider.setCollisionGroups(CollisionGroups.NPC);
            npc.fallProgress = 0;
            if (npc.kind === 'police' && wantedLevel > 0) {
              npc.state = 'chase';
              npc.alerted = true;
            } else if (npc.kind === 'civilian') {
              npc.state = 'flee';
              npc.fleeTimer = 7.0;
            } else {
              npc.state = 'walk';
            }
          }
        }
        this.syncVisualRig(npc, curPos, 0, clampedDt);
        continue;
      }

      // Active upright AI states
      if (npc.kind === 'police') {
        this.updatePoliceBehavior(npc, curPos, clampedDt, simTimeSec, playerPos, playerAlive, wantedLevel, context);
      } else {
        this.updateCivilianBehavior(npc, curPos, clampedDt, simTimeSec);
      }

      const vel = npc.rigidBody.linvel();
      const horizSpeed = Math.hypot(vel.x, vel.z);
      this.syncVisualRig(npc, curPos, horizSpeed, clampedDt);
    }

    for (const id of toRemove) {
      this.removeNpc(id);
    }

    // Periodic offscreen population replenishment & wanted-0 extra cop cleanup
    this.respawnCheckTimer += clampedDt;
    if (this.respawnCheckTimer >= 1.25) {
      this.respawnCheckTimer = 0;
      this.maintainPopulation(playerPos, wantedLevel);
    }

    this.updateTracers(clampedDt);
    this.updateHitBursts(clampedDt);
    this.updatePickups(clampedDt, playerPos, playerAlive);
  }

  private updateCivilianBehavior(
    npc: NpcRecord,
    curPos: Vec3,
    dt: number,
    simTimeSec: number,
  ): void {
    if (npc.state === 'flee') {
      npc.fleeTimer -= dt;
      const dx = curPos.x - npc.dangerOrigin.x;
      const dz = curPos.z - npc.dangerOrigin.z;
      const dist = Math.hypot(dx, dz);

      if (npc.fleeTimer <= 0 || dist > 42) {
        npc.state = 'walk';
        const nearest = this.cityLayout.nearestSidewalkNode(curPos.x, curPos.z);
        npc.currentNodeId = nearest.id;
        npc.targetNodeId = nearest.id;
        npc.prevNodeId = null;
        return;
      }

      let dirX = dist > 0.01 ? dx / dist : Math.sin(npc.yaw);
      let dirZ = dist > 0.01 ? dz / dist : Math.cos(npc.yaw);

      // Keep inside playable city bounds while fleeing
      const limit = this.cityLayout.playableHalfSize - 3;
      if (curPos.x > limit && dirX > 0) dirX = -0.6;
      if (curPos.x < -limit && dirX < 0) dirX = 0.6;
      if (curPos.z > limit && dirZ > 0) dirZ = -0.6;
      if (curPos.z < -limit && dirZ < 0) dirZ = 0.6;

      this.steerAndMove(npc, curPos, dirX, dirZ, npc.runSpeed, dt);
      return;
    }

    if (npc.state === 'crosswalk_wait') {
      npc.waitTimer += dt;
      this.setHorizontalVelocity(npc, curPos, 0, 0);

      if (npc.crossEdge && npc.targetNodeId) {
        const targetNode = this.cityLayout.sidewalkNodeMap.get(npc.targetNodeId);
        if (targetNode) {
          const targetYaw = Math.atan2(targetNode.x - curPos.x, targetNode.z - curPos.z);
          npc.yaw = this.lerpAngle(npc.yaw, targetYaw, Math.min(1, dt * 8));
        }

        const canCross = this.cityLayout.canPedestrianCross(
          simTimeSec,
          npc.crossEdge.crossAxis,
          npc.crossEdge.intersectionIndex,
        );
        if (canCross) {
          npc.state = 'walk';
          npc.waitTimer = 0;
          return;
        }
      }

      // Don't wait forever; pick a sidewalk edge along the same block if light stays red long
      if (npc.waitTimer > 10.5) {
        npc.waitTimer = 0;
        npc.state = 'walk';
        this.pickNextSidewalkTarget(npc, simTimeSec, true);
      }
      return;
    }

    // Standard 'walk' along sidewalk graph
    this.followSidewalkGraph(npc, curPos, npc.walkSpeed, dt, simTimeSec);
  }

  private updatePoliceBehavior(
    npc: NpcRecord,
    curPos: Vec3,
    dt: number,
    simTimeSec: number,
    playerPos: Vec3,
    playerAlive: boolean,
    wantedLevel: number,
    context: NpcUpdateContext,
  ): void {
    const isAlerted = wantedLevel > 0 && playerAlive;
    npc.alerted = isAlerted;
    if (npc.rig.gunGroup) {
      npc.rig.gunGroup.visible = isAlerted;
    }

    if (!isAlerted) {
      if (npc.state !== 'walk' && npc.state !== 'crosswalk_wait') {
        npc.state = 'walk';
        const nearest = this.cityLayout.nearestSidewalkNode(curPos.x, curPos.z);
        npc.currentNodeId = nearest.id;
        npc.targetNodeId = nearest.id;
        npc.pathNodes.length = 0;
      }
      if (npc.state === 'crosswalk_wait') {
        npc.waitTimer += dt;
        this.setHorizontalVelocity(npc, curPos, 0, 0);
        if (
          npc.crossEdge &&
          this.cityLayout.canPedestrianCross(
            simTimeSec,
            npc.crossEdge.crossAxis,
            npc.crossEdge.intersectionIndex,
          )
        ) {
          npc.state = 'walk';
          npc.waitTimer = 0;
        } else if (npc.waitTimer > 9) {
          npc.state = 'walk';
          this.pickNextSidewalkTarget(npc, simTimeSec, true);
        }
        return;
      }
      this.followSidewalkGraph(npc, curPos, npc.walkSpeed, dt, simTimeSec);
      return;
    }

    const dx = playerPos.x - curPos.x;
    const dz = playerPos.z - curPos.z;
    const distToPlayer = Math.hypot(dx, dz);
    const hasLos = distToPlayer < 46 && this.checkLineOfSight(curPos, playerPos);

    const attackRange = wantedLevel >= 3 ? 26 : 22;
    if (hasLos && distToPlayer <= attackRange) {
      if (npc.state !== 'attack') {
        npc.state = 'attack';
        // Brief aim windup so shots aren't instantaneous on corner peek
        npc.fireCooldown = Math.max(npc.fireCooldown, 0.35);
      }

      const aimYaw = Math.atan2(dx, dz);
      npc.yaw = this.lerpAngle(npc.yaw, aimYaw, Math.min(1, dt * 11));

      // Keep comfortable engagement distance (~7m..20m)
      if (distToPlayer < 5.5) {
        const backX = -dx / Math.max(distToPlayer, 0.01);
        const backZ = -dz / Math.max(distToPlayer, 0.01);
        this.steerAndMove(npc, curPos, backX, backZ, 1.8, dt, aimYaw);
      } else {
        this.setHorizontalVelocity(npc, curPos, 0, 0);
      }

      npc.fireCooldown -= dt;
      if (npc.fireCooldown <= 0) {
        this.firePoliceWeapon(npc, curPos, playerPos, wantedLevel, context);
        const baseCooldown = Math.max(0.58, 1.25 - wantedLevel * 0.14);
        npc.fireCooldown = baseCooldown + Math.random() * 0.25;
      }
      return;
    }

    // Otherwise 'chase' toward player (if LOS / close) or lastKnownPlayerPos
    npc.state = 'chase';
    const goalPos =
      hasLos || distToPlayer < 26 || !this.latestLastKnownPos
        ? playerPos
        : this.latestLastKnownPos;

    const chaseSpeed = npc.runSpeed + Math.min(0.8, (wantedLevel - 1) * 0.2);

    if (hasLos || distToPlayer < 14) {
      const gx = goalPos.x - curPos.x;
      const gz = goalPos.z - curPos.z;
      const gLen = Math.hypot(gx, gz);
      if (gLen > 0.2) {
        this.steerAndMove(npc, curPos, gx / gLen, gz / gLen, chaseSpeed, dt);
      }
    } else {
      // Navigate around city blocks via sidewalk graph A*
      npc.pathRefreshTimer -= dt;
      if (npc.pathRefreshTimer <= 0 || npc.pathNodes.length === 0) {
        npc.pathRefreshTimer = 0.65;
        npc.pathNodes = this.computeSidewalkPath(curPos, goalPos);
      }

      let targetPoint: Vec3 = goalPos;
      while (npc.pathNodes.length > 0) {
        const node = this.cityLayout.sidewalkNodeMap.get(npc.pathNodes[0]);
        if (!node) {
          npc.pathNodes.shift();
          continue;
        }
        if (Math.hypot(node.x - curPos.x, node.z - curPos.z) < 1.6) {
          npc.pathNodes.shift();
          continue;
        }
        targetPoint = node;
        break;
      }

      const tx = targetPoint.x - curPos.x;
      const tz = targetPoint.z - curPos.z;
      const tLen = Math.hypot(tx, tz);
      if (tLen > 0.2) {
        this.steerAndMove(npc, curPos, tx / tLen, tz / tLen, chaseSpeed, dt);
      } else {
        this.setHorizontalVelocity(npc, curPos, 0, 0);
      }
    }
  }

  private firePoliceWeapon(
    npc: NpcRecord,
    copPos: Vec3,
    playerPos: Vec3,
    wantedLevel: number,
    context: NpcUpdateContext,
  ): void {
    const dx = playerPos.x - copPos.x;
    const dz = playerPos.z - copPos.z;
    const horizDist = Math.hypot(dx, dz);
    if (horizDist < 0.1) return;

    const muzzleOrigin: Vec3 = {
      x: copPos.x + Math.sin(npc.yaw) * 0.45 - Math.cos(npc.yaw) * 0.22,
      y: copPos.y + 1.32,
      z: copPos.z + Math.cos(npc.yaw) * 0.45 + Math.sin(npc.yaw) * 0.22,
    };

    const targetAim: Vec3 = {
      x: playerPos.x,
      y: playerPos.y + (this.latestPlayerVehicleId ? 0.65 : 1.05),
      z: playerPos.z,
    };

    const aimX = targetAim.x - muzzleOrigin.x;
    const aimY = targetAim.y - muzzleOrigin.y;
    const aimZ = targetAim.z - muzzleOrigin.z;
    const aimLen = Math.hypot(aimX, aimY, aimZ) || 1;

    // Balanced inaccuracy: tighter at higher stars, wider if player moves fast
    const pVel = context.playerVelocity;
    const playerSpeed = pVel ? Math.hypot(pVel.x, pVel.z) : 0;
    const speedSpread = Math.min(0.06, playerSpeed * 0.0025);
    const baseSpread = Math.max(0.045, 0.095 - wantedLevel * 0.01) + speedSpread;

    const dirX = aimX / aimLen + (Math.random() - 0.5) * 2 * baseSpread;
    const dirY = aimY / aimLen + (Math.random() - 0.5) * baseSpread * 0.7;
    const dirZ = aimZ / aimLen + (Math.random() - 0.5) * 2 * baseSpread;
    const len = Math.hypot(dirX, dirY, dirZ) || 1;
    const shotDir: Vec3 = { x: dirX / len, y: dirY / len, z: dirZ / len };

    npc.muzzleFlashTimer = 0.065;
    npc.recoilTimer = 0.14;
    if (npc.rig.muzzleFlash) npc.rig.muzzleFlash.visible = true;

    this.callbacks.onWeaponFire?.('pistol', 'npc', muzzleOrigin);

    const maxRange = 34;
    const hit = this.physics.raycast(muzzleOrigin, shotDir, maxRange, {
      collisionGroups: CollisionGroups.POLICE_WEAPON_RAY,
      excludeEntityIds: [npc.id],
    });

    const endPoint: Vec3 = hit
      ? hit.point
      : {
          x: muzzleOrigin.x + shotDir.x * maxRange,
          y: muzzleOrigin.y + shotDir.y * maxRange,
          z: muzzleOrigin.z + shotDir.z * maxRange,
        };

    this.spawnTracer(muzzleOrigin, endPoint, '#ffd166');

    if (!hit) return;

    const baseDamage = 6 + Math.min(4, wantedLevel);
    const targetType = hit.entity?.entityType ?? 'none';
    const targetId = hit.entity?.entityId ?? '';

    this.callbacks.onWeaponHit?.({
      weaponId: 'pistol',
      shooterType: 'npc',
      shooterId: npc.id,
      targetType,
      targetId,
      point: hit.point,
      normal: hit.normal,
      direction: shotDir,
      damage: baseDamage,
      impulse: 2.2,
      distance: hit.distance,
    });

    if (targetType === 'player') {
      this.callbacks.onPlayerDamaged?.(baseDamage, 'npc', muzzleOrigin);
      this.spawnHitBurst(hit.point, '#ff595e', 4);
    } else if (targetType === 'vehicle') {
      context.onVehicleDamaged?.(targetId, baseDamage * 0.85, hit.point);
      if (this.latestPlayerVehicleId && targetId === this.latestPlayerVehicleId && Math.random() < 0.25) {
        this.callbacks.onPlayerDamaged?.(Math.max(2, Math.round(baseDamage * 0.45)), 'npc', muzzleOrigin);
      }
      this.spawnHitBurst(hit.point, '#ffd166', 4);
    } else {
      this.spawnHitBurst(hit.point, '#adb5bd', 3);
    }
  }

  private followSidewalkGraph(
    npc: NpcRecord,
    curPos: Vec3,
    speed: number,
    dt: number,
    simTimeSec: number,
  ): void {
    if (!npc.targetNodeId) {
      this.pickNextSidewalkTarget(npc, simTimeSec);
    }
    const targetNode = npc.targetNodeId
      ? this.cityLayout.sidewalkNodeMap.get(npc.targetNodeId)
      : undefined;

    if (!targetNode) {
      this.pickNextSidewalkTarget(npc, simTimeSec);
      return;
    }

    const dx = targetNode.x - curPos.x;
    const dz = targetNode.z - curPos.z;
    const dist = Math.hypot(dx, dz);

    if (dist < 1.15) {
      npc.prevNodeId = npc.currentNodeId;
      npc.currentNodeId = targetNode.id;
      npc.crossEdge = null;
      this.pickNextSidewalkTarget(npc, simTimeSec);
      return;
    }

    // Stuck detection so pedestrians don't wedge on corners/cars
    npc.stuckTimer += dt;
    if (npc.stuckTimer >= 2.0) {
      const moved = Math.hypot(
        curPos.x - npc.lastProgressPos.x,
        curPos.z - npc.lastProgressPos.z,
      );
      npc.lastProgressPos = { ...curPos };
      npc.stuckTimer = 0;
      if (moved < 0.35) {
        this.pickNextSidewalkTarget(npc, simTimeSec, true);
        return;
      }
    }

    const moveSpeed = npc.crossEdge ? speed * 1.2 : speed;
    this.steerAndMove(npc, curPos, dx / dist, dz / dist, moveSpeed, dt);
  }

  private pickNextSidewalkTarget(
    npc: NpcRecord,
    simTimeSec: number,
    avoidCrosswalk = false,
  ): void {
    const curNode =
      this.cityLayout.sidewalkNodeMap.get(npc.currentNodeId) ??
      this.cityLayout.nearestSidewalkNode(npc.rig.root.position.x, npc.rig.root.position.z);
    npc.currentNodeId = curNode.id;

    let candidates = curNode.edges.filter((e) => e.toId !== npc.prevNodeId);
    if (avoidCrosswalk) {
      const nonCross = candidates.filter((e) => !e.isCrosswalk);
      if (nonCross.length > 0) candidates = nonCross;
    }
    if (candidates.length === 0) {
      candidates = curNode.edges;
    }
    if (candidates.length === 0) return;

    const chosen = candidates[Math.floor(Math.random() * candidates.length)];
    npc.targetNodeId = chosen.toId;

    if (chosen.isCrosswalk && chosen.crossAxis && chosen.intersectionIndex !== undefined) {
      npc.crossEdge = {
        crossAxis: chosen.crossAxis,
        intersectionIndex: chosen.intersectionIndex,
      };
      const canCross = this.cityLayout.canPedestrianCross(
        simTimeSec,
        chosen.crossAxis,
        chosen.intersectionIndex,
      );
      if (!canCross) {
        npc.state = 'crosswalk_wait';
        npc.waitTimer = 0;
        return;
      }
    } else {
      npc.crossEdge = null;
    }
  }

  private steerAndMove(
    npc: NpcRecord,
    curPos: Vec3,
    desiredX: number,
    desiredZ: number,
    speed: number,
    dt: number,
    overrideFacingYaw?: number,
  ): void {
    let steerX = desiredX;
    let steerZ = desiredZ;

    // 1. Repulsion from buildings & park features
    for (const b of this.cityLayout.buildings) {
      const margin = 0.65;
      const cx = Math.max(b.rect.minX, Math.min(curPos.x, b.rect.maxX));
      const cz = Math.max(b.rect.minZ, Math.min(curPos.z, b.rect.maxZ));
      const rx = curPos.x - cx;
      const rz = curPos.z - cz;
      const d = Math.hypot(rx, rz);
      if (d < margin) {
        const nx = d > 0.001 ? rx / d : 0;
        const nz = d > 0.001 ? rz / d : 1;
        const push = (margin - d) * 3.2;
        steerX += nx * push;
        steerZ += nz * push;
        // Slide tangentially if pushing straight into facade
        const dot = steerX * nx + steerZ * nz;
        if (dot < 0) {
          steerX -= dot * nx;
          steerZ -= dot * nz;
        }
      }
    }

    // Park fountain avoidance
    const fPos = this.cityLayout.park.fountainPos;
    const fAvoid = this.cityLayout.park.fountainRadius + 0.75;
    const fdx = curPos.x - fPos.x;
    const fdz = curPos.z - fPos.z;
    const fDist = Math.hypot(fdx, fdz);
    if (fDist < fAvoid && fDist > 0.01) {
      const push = (fAvoid - fDist) * 2.5;
      steerX += (fdx / fDist) * push;
      steerZ += (fdz / fDist) * push;
    }

    // Park trees avoidance
    for (const t of this.cityLayout.park.trees) {
      const tdx = curPos.x - t.x;
      const tdz = curPos.z - t.z;
      const tDist = Math.hypot(tdx, tdz);
      if (tDist < 1.05 && tDist > 0.01) {
        const push = (1.05 - tDist) * 2.4;
        steerX += (tdx / tDist) * push;
        steerZ += (tdz / tDist) * push;
      }
    }

    // 2. Dynamic vehicle avoidance
    for (const v of this.latestVehicles) {
      if (v.isDestroyed) continue;
      const vdx = curPos.x - v.position.x;
      const vdz = curPos.z - v.position.z;
      const vDist = Math.hypot(vdx, vdz);
      const avoidRadius = 2.65;
      if (vDist < avoidRadius && vDist > 0.01) {
        const push = ((avoidRadius - vDist) / avoidRadius) * 2.8;
        steerX += (vdx / vDist) * push;
        steerZ += (vdz / vDist) * push;
      }
    }

    // 3. NPC separation so crowds don't stack
    for (const other of this.npcs.values()) {
      if (other.id === npc.id || other.state === 'dead') continue;
      const oPos = other.rig.root.position;
      const odx = curPos.x - oPos.x;
      const odz = curPos.z - oPos.z;
      const oDist = Math.hypot(odx, odz);
      if (oDist < 0.95 && oDist > 0.01) {
        const push = ((0.95 - oDist) / 0.95) * 1.4;
        steerX += (odx / oDist) * push;
        steerZ += (odz / oDist) * push;
      }
    }

    const sLen = Math.hypot(steerX, steerZ);
    const dirX = sLen > 0.01 ? steerX / sLen : desiredX;
    const dirZ = sLen > 0.01 ? steerZ / sLen : desiredZ;

    const targetYaw = overrideFacingYaw ?? Math.atan2(dirX, dirZ);
    npc.yaw = this.lerpAngle(npc.yaw, targetYaw, Math.min(1, dt * 10));

    this.setHorizontalVelocity(npc, curPos, dirX * speed, dirZ * speed);
  }

  private setHorizontalVelocity(npc: NpcRecord, curPos: Vec3, vx: number, vz: number): void {
    const curVel = npc.rigidBody.linvel();
    let vy = curVel.y;

    // Smooth step-up assist when stepping from street (y=0) onto sidewalk curb (y=0.18)
    const speed = Math.hypot(vx, vz);
    if (speed > 0.2 && curPos.y < this.cityLayout.sidewalkHeight - 0.04) {
      const aheadX = curPos.x + (vx / speed) * 0.42;
      const aheadZ = curPos.z + (vz / speed) * 0.42;
      if (this.isPointOnSidewalk(aheadX, aheadZ) && vy <= 0.4) {
        vy = 2.45;
      }
    }

    npc.rigidBody.setLinvel({ x: vx, y: vy, z: vz }, true);
  }

  private dampenFallVelocity(npc: NpcRecord, dt: number): void {
    const vel = npc.rigidBody.linvel();
    const damp = Math.exp(-3.8 * dt);
    npc.rigidBody.setLinvel({ x: vel.x * damp, y: vel.y, z: vel.z * damp }, true);
  }

  private syncVisualRig(npc: NpcRecord, curPos: Vec3, horizSpeed: number, dt: number): void {
    const { rig } = npc;
    rig.root.position.set(curPos.x, curPos.y, curPos.z);
    rig.root.rotation.y = npc.yaw;

    if (npc.state === 'knockdown' || npc.state === 'dead') {
      const t = npc.fallProgress;
      const smooth = t * t * (3 - 2 * t);
      rig.pelvis.position.y = 0.84 * (1 - smooth) + 0.16 * smooth;
      rig.pelvis.rotation.x = npc.fallSign * (Math.PI * 0.48) * smooth;
      rig.pelvis.rotation.z = npc.fallRoll * smooth;
      rig.torso.rotation.set(0.12 * smooth, 0, 0);
      rig.head.rotation.set(-0.2 * smooth, 0.25 * smooth, 0);
      rig.leftArm.rotation.set(-0.4 * smooth, 0, 0.72 * smooth);
      rig.rightArm.rotation.set(-0.3 * smooth, 0, -0.72 * smooth);
      rig.leftLeg.rotation.set(0.24 * npc.fallSign * smooth, 0, 0.15 * smooth);
      rig.rightLeg.rotation.set(-0.18 * npc.fallSign * smooth, 0, -0.15 * smooth);
      return;
    }

    // Reset fall pose cleanly
    rig.pelvis.rotation.set(0, 0, 0);
    const flinchX = npc.hitFlashTimer > 0 ? -0.28 * (npc.hitFlashTimer / 0.12) : 0;

    if (npc.state === 'attack') {
      rig.pelvis.position.y = 0.82;
      rig.torso.rotation.set(0.06 + flinchX, -0.18, 0);
      rig.head.rotation.set(0, 0.16, 0);
      const kick = npc.recoilTimer > 0 ? Math.sin((npc.recoilTimer / 0.14) * Math.PI) * 0.28 : 0;
      rig.rightArm.rotation.set(-Math.PI * 0.5 - kick, 0, 0);
      rig.leftArm.rotation.set(-Math.PI * 0.42, 0.32, 0);
      const stepBob = horizSpeed > 0.3 ? Math.sin(npc.animPhase * 8) * 0.25 : 0;
      rig.leftLeg.rotation.set(0.18 + stepBob, 0, 0.06);
      rig.rightLeg.rotation.set(-0.18 - stepBob, 0, -0.06);
      if (horizSpeed > 0.3) npc.animPhase += dt * 1.4;
      return;
    }

    if (horizSpeed > 0.25) {
      const isRunning = npc.state === 'flee' || npc.state === 'chase';
      const freq = isRunning ? 12.5 : 7.0;
      const amp = isRunning ? 0.88 : 0.52;
      npc.animPhase += dt * (horizSpeed / 1.8);
      const swing = Math.sin(npc.animPhase * freq * 0.45) * amp;
      const bob = Math.abs(Math.sin(npc.animPhase * freq * 0.45)) * (isRunning ? 0.065 : 0.032);

      rig.pelvis.position.y = 0.84 + bob;
      rig.torso.rotation.set((isRunning ? 0.16 : 0.04) + flinchX, swing * 0.08, 0);
      rig.head.rotation.set(isRunning ? -0.08 : 0, 0, 0);

      rig.leftLeg.rotation.set(swing, 0, 0);
      rig.rightLeg.rotation.set(-swing, 0, 0);

      if (npc.state === 'flee') {
        // Panicked raised arm pump
        rig.leftArm.rotation.set(-0.95 - swing * 0.65, 0, 0.22);
        rig.rightArm.rotation.set(-0.95 + swing * 0.65, 0, -0.22);
      } else if (npc.kind === 'police' && npc.state === 'chase') {
        rig.leftArm.rotation.set(swing * 0.8, 0, 0);
        rig.rightArm.rotation.set(-0.85, 0, 0);
      } else {
        rig.leftArm.rotation.set(-swing * 0.85, 0, 0.05);
        rig.rightArm.rotation.set(swing * 0.85, 0, -0.05);
      }
      return;
    }

    // Idle / crosswalk wait
    npc.animPhase += dt;
    const idleLook = npc.state === 'crosswalk_wait' ? Math.sin(npc.animPhase * 1.4) * 0.28 : 0;
    const breath = Math.sin(npc.animPhase * 2.2) * 0.01;
    rig.pelvis.position.y = 0.84 + breath;
    rig.torso.rotation.set(0, 0, 0);
    rig.head.rotation.set(0, idleLook, 0);
    rig.leftArm.rotation.set(0, 0, 0.06);
    rig.rightArm.rotation.set(0, 0, -0.06);
    rig.leftLeg.rotation.set(0, 0, 0);
    rig.rightLeg.rotation.set(0, 0, 0);
  }

  /**
   * Handles a weapon hit against an NPC from PlayerController / WeaponSystem.
   */
  handleWeaponHit(hit: WeaponHitEvent): boolean {
    if (hit.targetType !== 'npc') return false;
    const npc = this.npcs.get(hit.targetId);
    if (!npc || npc.state === 'dead') return false;

    const pos = npc.rig.root.position;
    const hitVec: Vec3 = {
      x: hit.direction.x,
      y: hit.direction.y,
      z: hit.direction.z,
    };

    const isFists = hit.weaponId === 'fists';
    const isHeavy = hit.weaponId === 'shotgun' && hit.distance < 10;
    const knockSpeed = isFists ? 6.5 : hit.impulse * 0.9;

    const wasAlive = npc.health > 0;
    npc.health = Math.max(0, npc.health - hit.damage);
    npc.hitFlashTimer = 0.12;

    this.spawnHitBurst(hit.point, '#e63946', isHeavy ? 7 : 4);

    if (hit.shooterType === 'player') {
      if (npc.kind === 'police') {
        this.callbacks.onCrime?.('assault', { x: pos.x, y: pos.y, z: pos.z }, npc.id);
      } else {
        this.callbacks.onCrime?.('assault', { x: pos.x, y: pos.y, z: pos.z }, npc.id);
      }
    }

    if (npc.health <= 0 && wasAlive) {
      this.killNpc(
        npc,
        {
          x: hitVec.x * Math.max(4.5, knockSpeed),
          y: 2.8,
          z: hitVec.z * Math.max(4.5, knockSpeed),
        },
        'player',
      );
    } else if (isFists || isHeavy) {
      this.knockdownNpc(
        npc,
        {
          x: hitVec.x * knockSpeed,
          y: 2.5,
          z: hitVec.z * knockSpeed,
        },
        1.8,
      );
    } else {
      // Civilian flees away from shooter; police immediately chase
      if (npc.kind === 'civilian') {
        npc.state = 'flee';
        npc.dangerOrigin = {
          x: pos.x - hitVec.x * 5,
          y: pos.y,
          z: pos.z - hitVec.z * 5,
        };
        npc.fleeTimer = 8.5;
      } else {
        npc.state = 'chase';
        npc.alerted = true;
      }
    }

    return true;
  }

  /**
   * Triggers panic 'flee' in civilians near gunfire.
   */
  notifyGunfire(origin: Vec3, _shooterType: 'player' | 'npc' = 'player', radius = 26): void {
    const rSq = radius * radius;
    for (const npc of this.npcs.values()) {
      if (npc.state === 'dead' || npc.state === 'knockdown') continue;
      const p = npc.rig.root.position;
      const dx = p.x - origin.x;
      const dz = p.z - origin.z;
      if (dx * dx + dz * dz > rSq) continue;

      if (npc.kind === 'civilian') {
        npc.state = 'flee';
        npc.dangerOrigin = { ...origin };
        npc.fleeTimer = 7.0 + Math.random() * 3.0;
      } else if (this.latestWantedLevel > 0) {
        npc.state = 'chase';
        npc.alerted = true;
      }
    }
  }

  /**
   * Applies radial explosion damage + launch velocity to nearby NPCs and panics survivors.
   */
  notifyExplosion(event: ExplosionEvent): void {
    const damageRadius = Math.max(event.radius, 8);
    const panicRadius = damageRadius * 3.2;

    for (const npc of this.npcs.values()) {
      if (npc.state === 'dead') continue;
      const p = npc.rig.root.position;
      const dx = p.x - event.origin.x;
      const dy = p.y - event.origin.y;
      const dz = p.z - event.origin.z;
      const dist = Math.hypot(dx, dy, dz);

      if (dist <= damageRadius) {
        const falloff = Math.max(0, 1 - dist / damageRadius);
        const dmg = event.maxDamage * (0.35 + 0.85 * falloff);
        const safeLen = Math.max(dist, 0.35);
        const launch = 6 + falloff * 11;
        const knockVel: Vec3 = {
          x: (dx / safeLen) * launch,
          y: 4.0 + falloff * 5.5,
          z: (dz / safeLen) * launch,
        };

        npc.health = Math.max(0, npc.health - dmg);
        if (npc.health <= 0) {
          this.killNpc(npc, knockVel, 'explosion');
        } else {
          this.knockdownNpc(npc, knockVel, 2.4);
        }
      } else if (dist <= panicRadius && npc.kind === 'civilian' && npc.state !== 'knockdown') {
        npc.state = 'flee';
        npc.dangerOrigin = { ...event.origin };
        npc.fleeTimer = 9.0;
      }
    }
  }

  private handleVehiclePhysicsCollision(
    npcId: string,
    vehicleId: string,
    vehicleColliderHandle: number,
  ): void {
    const npc = this.npcs.get(npcId);
    if (!npc || npc.state === 'dead' || npc.impactCooldown > 0) return;

    const vehCollider = this.physics.world.getCollider(vehicleColliderHandle);
    const vehBody = vehCollider ? vehCollider.parent() : null;
    const vehVel = vehBody ? vehBody.linvel() : { x: 0, y: 0, z: 0 };
    const npcVel = npc.rigidBody.linvel();

    const relVx = vehVel.x - npcVel.x;
    const relVz = vehVel.z - npcVel.z;
    const speedMs = Math.hypot(relVx, relVz);

    if (speedMs < 2.8) return;

    this.applyVehicleHitToNpc(npc, vehicleId, vehVel, speedMs);
  }

  private checkVehicleProximityHazard(npc: NpcRecord, curPos: Vec3, _dt: number): void {
    for (const v of this.latestVehicles) {
      if (v.isDestroyed) continue;
      const speedMs = v.speedKmh / 3.6;
      if (speedMs < 4.5) continue;

      const dx = curPos.x - v.position.x;
      const dz = curPos.z - v.position.z;
      const dist = Math.hypot(dx, dz);

      // Fast moving vehicle backup impact check
      if (dist < 1.35 && speedMs >= 5.0) {
        this.applyVehicleHitToNpc(npc, v.id, v.velocity, speedMs);
        return;
      }

      // Civilian dodges/flees away from fast approaching car
      if (npc.kind === 'civilian' && dist < 8.5 && speedMs >= 7.0) {
        const approachDot = (dx * v.velocity.x + dz * v.velocity.z) / (dist * speedMs);
        if (approachDot > 0.45) {
          npc.state = 'flee';
          npc.dangerOrigin = { ...v.position };
          npc.fleeTimer = 4.5;
        }
      }
    }
  }

  private applyVehicleHitToNpc(
    npc: NpcRecord,
    vehicleId: string,
    vehVel: Vec3,
    speedMs: number,
  ): void {
    npc.impactCooldown = 0.45;
    const npcPos = npc.rig.root.position;
    const vLen = Math.hypot(vehVel.x, vehVel.z) || 1;
    const nx = vehVel.x / vLen;
    const nz = vehVel.z / vLen;

    const vehInfo = this.latestVehicles.find((v) => v.id === vehicleId);
    const isPlayerDriver =
      vehInfo?.driver === 'player' ||
      (this.latestPlayerVehicleId !== null && this.latestPlayerVehicleId === vehicleId);

    const damage = speedMs >= 9.5 ? 120 : Math.max(12, (speedMs - 2.6) * 14);
    const launchFactor = Math.min(14, speedMs * 1.15);
    const knockVel: Vec3 = {
      x: nx * launchFactor + (Math.random() - 0.5) * 2.2,
      y: Math.min(6.5, 2.2 + speedMs * 0.35),
      z: nz * launchFactor + (Math.random() - 0.5) * 2.2,
    };

    npc.health = Math.max(0, npc.health - damage);

    if (isPlayerDriver) {
      this.callbacks.onCrime?.('assault', { x: npcPos.x, y: npcPos.y, z: npcPos.z }, npc.id);
    }

    if (npc.health <= 0) {
      this.killNpc(npc, knockVel, 'vehicle');
    } else {
      this.knockdownNpc(npc, knockVel, 2.0);
    }
  }

  private knockdownNpc(npc: NpcRecord, knockVel: Vec3, duration: number): void {
    npc.state = 'knockdown';
    npc.knockdownTimer = duration;
    npc.fallProgress = 0.05;
    npc.fallSign = this.computeFallSign(npc.yaw, knockVel);
    npc.fallRoll = (Math.random() - 0.5) * 0.7;
    npc.collider.setCollisionGroups(NPC_COLLISION_KNOCKDOWN);
    npc.rigidBody.setLinvel(knockVel, true);
  }

  private killNpc(
    npc: NpcRecord,
    knockVel: Vec3,
    killerType: 'player' | 'vehicle' | 'explosion',
  ): void {
    const pos = npc.rig.root.position;
    npc.state = 'dead';
    npc.health = 0;
    npc.deadTimer = 0;
    npc.fallProgress = 0.05;
    npc.fallSign = this.computeFallSign(npc.yaw, knockVel);
    npc.fallRoll = (Math.random() - 0.5) * 0.9;
    npc.collider.setCollisionGroups(NPC_COLLISION_DEAD);
    npc.rigidBody.setLinvel(knockVel, true);
    if (npc.rig.muzzleFlash) npc.rig.muzzleFlash.visible = false;

    const dropPos: Vec3 = {
      x: pos.x,
      y: this.getGroundHeightAt(pos.x, pos.z),
      z: pos.z,
    };

    if (!npc.dropAwarded) {
      npc.dropAwarded = true;
      const cashAmount =
        npc.kind === 'police'
          ? 45 + Math.floor(Math.random() * 41)
          : 15 + Math.floor(Math.random() * 31);
      this.spawnCashPickup(dropPos, cashAmount);

      if (npc.kind === 'police') {
        this.callbacks.onCrime?.('officer_down', dropPos, npc.id);
      }

      this.callbacks.onNpcKilled?.(this.toNpcInfo(npc), killerType, dropPos);
    }
  }

  private computeFallSign(yaw: number, vel: Vec3): number {
    const fx = Math.sin(yaw);
    const fz = Math.cos(yaw);
    const dot = fx * vel.x + fz * vel.z;
    return dot >= 0 ? 1 : -1;
  }

  /**
   * Spawns a police officer at the given world position (used by WantedSystem escalation).
   */
  spawnPoliceOfficer(position: Vec3, yaw = 0, alerted = true): NpcInfo | null {
    const id = `npc_cop_spawn_${this.nextSpawnUid++}`;
    const nearestNode = this.cityLayout.nearestSidewalkNode(position.x, position.z);
    const npc = this.createNpc(id, 'police', position, yaw, nearestNode.id, alerted, true);
    return this.toNpcInfo(npc);
  }

  /**
   * Deploys 1-2 armed officers right beside an arrived police cruiser.
   */
  deployOfficersFromCruiser(cruiserPos: Vec3, cruiserYaw: number, count = 2): NpcInfo[] {
    const deployed: NpcInfo[] = [];
    const safeCount = Math.max(1, Math.min(2, count));
    const leftX = Math.cos(cruiserYaw);
    const leftZ = -Math.sin(cruiserYaw);

    for (let i = 0; i < safeCount; i++) {
      const side = i === 0 ? 1 : -1;
      const offsetDist = 1.65;
      const spawnX = Math.max(
        -this.cityLayout.playableHalfSize,
        Math.min(this.cityLayout.playableHalfSize, cruiserPos.x + leftX * offsetDist * side),
      );
      const spawnZ = Math.max(
        -this.cityLayout.playableHalfSize,
        Math.min(this.cityLayout.playableHalfSize, cruiserPos.z + leftZ * offsetDist * side),
      );
      const y = this.getGroundHeightAt(spawnX, spawnZ) + 0.05;
      const info = this.spawnPoliceOfficer({ x: spawnX, y, z: spawnZ }, cruiserYaw, true);
      if (info) deployed.push(info);
    }
    return deployed;
  }

  syncPoliceTargets(wantedLevel: number, lastKnownPos: Vec3 | null, _playerPos: Vec3): void {
    this.latestWantedLevel = wantedLevel;
    this.latestLastKnownPos = lastKnownPos ? { ...lastKnownPos } : null;

    for (const npc of this.npcs.values()) {
      if (npc.kind !== 'police' || npc.state === 'dead' || npc.state === 'knockdown') continue;
      if (wantedLevel > 0) {
        npc.alerted = true;
        if (npc.state === 'walk' || npc.state === 'crosswalk_wait') {
          npc.state = 'chase';
        }
      } else {
        npc.alerted = false;
      }
    }
  }

  clearPoliceAlert(): void {
    this.latestWantedLevel = 0;
    this.latestLastKnownPos = null;
    for (const npc of this.npcs.values()) {
      if (npc.kind !== 'police') continue;
      npc.alerted = false;
      if (npc.state === 'chase' || npc.state === 'attack') {
        npc.state = 'walk';
        const nearest = this.cityLayout.nearestSidewalkNode(
          npc.rig.root.position.x,
          npc.rig.root.position.z,
        );
        npc.currentNodeId = nearest.id;
        npc.targetNodeId = nearest.id;
        npc.pathNodes.length = 0;
      }
    }
  }

  hasPoliceLineOfSight(playerPos: Vec3, maxDist = 46): boolean {
    for (const npc of this.npcs.values()) {
      if (npc.kind !== 'police' || npc.state === 'dead' || npc.state === 'knockdown') continue;
      const p = npc.rig.root.position;
      const dist = Math.hypot(playerPos.x - p.x, playerPos.z - p.z);
      if (dist <= maxDist && this.checkLineOfSight(p, playerPos)) {
        return true;
      }
    }
    return false;
  }

  private checkLineOfSight(fromPos: Vec3, toPos: Vec3): boolean {
    const origin: Vec3 = { x: fromPos.x, y: fromPos.y + 1.4, z: fromPos.z };
    const target: Vec3 = { x: toPos.x, y: toPos.y + 1.1, z: toPos.z };
    const dx = target.x - origin.x;
    const dy = target.y - origin.y;
    const dz = target.z - origin.z;
    const dist = Math.hypot(dx, dy, dz);
    if (dist < 0.2) return true;

    const hit = this.physics.raycast(origin, { x: dx, y: dy, z: dz }, dist - 0.35, {
      collisionGroups: CollisionGroups.CAMERA_RAY,
    });
    return hit === null;
  }

  private maintainPopulation(playerPos: Vec3, wantedLevel: number): void {
    let aliveCivs = 0;
    let aliveCops = 0;
    const extraFarCops: string[] = [];

    for (const npc of this.npcs.values()) {
      if (npc.state === 'dead') continue;
      if (npc.kind === 'civilian') {
        aliveCivs++;
      } else {
        aliveCops++;
        if (wantedLevel === 0 && npc.isExtraPolice) {
          const p = npc.rig.root.position;
          if (Math.hypot(p.x - playerPos.x, p.z - playerPos.z) > 48) {
            extraFarCops.push(npc.id);
          }
        }
      }
    }

    for (const id of extraFarCops) {
      this.removeNpc(id);
      aliveCops--;
    }

    // Respawn missing civilians offscreen on sidewalk nodes
    if (aliveCivs < TARGET_CIVILIAN_COUNT) {
      const node = this.pickOffscreenSidewalkNode(playerPos, 38, 95);
      if (node) {
        const id = `npc_civ_respawn_${this.nextSpawnUid++}`;
        this.createNpc(
          id,
          'civilian',
          { x: node.x, y: node.y + 0.05, z: node.z },
          Math.random() * Math.PI * 2,
          node.id,
          false,
          false,
        );
      }
    }

    // Keep baseline patrolling cops when calm
    if (wantedLevel === 0 && aliveCops < BASE_PATROL_POLICE_COUNT) {
      const node = this.pickOffscreenSidewalkNode(playerPos, 40, 95);
      if (node) {
        const id = `npc_cop_patrol_${this.nextSpawnUid++}`;
        this.createNpc(
          id,
          'police',
          { x: node.x, y: node.y + 0.05, z: node.z },
          Math.random() * Math.PI * 2,
          node.id,
          false,
          false,
        );
      }
    }
  }

  private pickOffscreenSidewalkNode(
    playerPos: Vec3,
    minDist: number,
    maxDist: number,
  ): SidewalkNode | null {
    const candidates = this.cityLayout.sidewalkNodes.filter((n) => {
      if (n.id.includes('ring')) return false;
      const d = Math.hypot(n.x - playerPos.x, n.z - playerPos.z);
      return d >= minDist && d <= maxDist;
    });
    if (candidates.length === 0) return null;
    return candidates[Math.floor(Math.random() * candidates.length)];
  }

  private computeSidewalkPath(startPos: Vec3, goalPos: Vec3): string[] {
    const startNode = this.cityLayout.nearestSidewalkNode(startPos.x, startPos.z);
    const goalNode = this.cityLayout.nearestSidewalkNode(goalPos.x, goalPos.z);
    if (startNode.id === goalNode.id) return [goalNode.id];

    const open = new Set<string>([startNode.id]);
    const cameFrom = new Map<string, string>();
    const gScore = new Map<string, number>([[startNode.id, 0]]);
    const fScore = new Map<string, number>([
      [startNode.id, Math.hypot(goalNode.x - startNode.x, goalNode.z - startNode.z)],
    ]);

    while (open.size > 0) {
      let currentId = '';
      let bestF = Infinity;
      for (const id of open) {
        const f = fScore.get(id) ?? Infinity;
        if (f < bestF) {
          bestF = f;
          currentId = id;
        }
      }

      if (currentId === goalNode.id) {
        const path: string[] = [currentId];
        while (cameFrom.has(currentId)) {
          currentId = cameFrom.get(currentId)!;
          path.unshift(currentId);
        }
        return path;
      }

      open.delete(currentId);
      const curNode = this.cityLayout.sidewalkNodeMap.get(currentId);
      if (!curNode) continue;
      const curG = gScore.get(currentId) ?? Infinity;

      for (const edge of curNode.edges) {
        const neighbor = this.cityLayout.sidewalkNodeMap.get(edge.toId);
        if (!neighbor) continue;
        const stepCost = Math.hypot(neighbor.x - curNode.x, neighbor.z - curNode.z);
        const tentativeG = curG + stepCost;
        if (tentativeG < (gScore.get(neighbor.id) ?? Infinity)) {
          cameFrom.set(neighbor.id, currentId);
          gScore.set(neighbor.id, tentativeG);
          const h = Math.hypot(goalNode.x - neighbor.x, goalNode.z - neighbor.z);
          fScore.set(neighbor.id, tentativeG + h);
          open.add(neighbor.id);
        }
      }
    }

    return [goalNode.id];
  }

  private spawnTracer(start: Vec3, end: Vec3, color: string): void {
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const dz = end.z - start.z;
    const length = Math.max(0.1, Math.hypot(dx, dy, dz));

    const material = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.9,
    });
    const mesh = new THREE.Mesh(this.tracerGeo, material);
    mesh.scale.set(1, 1, length);
    mesh.position.set(
      (start.x + end.x) * 0.5,
      (start.y + end.y) * 0.5,
      (start.z + end.z) * 0.5,
    );
    mesh.lookAt(end.x, end.y, end.z);
    this.scene.add(mesh);

    this.tracers.push({ mesh, material, age: 0, maxAge: 0.09 });
  }

  private updateTracers(dt: number): void {
    for (let i = this.tracers.length - 1; i >= 0; i--) {
      const t = this.tracers[i];
      t.age += dt;
      if (t.age >= t.maxAge) {
        this.scene.remove(t.mesh);
        t.material.dispose();
        this.tracers.splice(i, 1);
      } else {
        t.material.opacity = 0.9 * (1 - t.age / t.maxAge);
      }
    }
  }

  private spawnHitBurst(point: Vec3, color: string, count: number): void {
    for (let i = 0; i < count; i++) {
      const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.95 });
      const mesh = new THREE.Mesh(this.burstGeo, mat);
      mesh.position.set(point.x, point.y, point.z);
      this.scene.add(mesh);

      this.hitBursts.push({
        mesh,
        material: mat,
        velocity: {
          x: (Math.random() - 0.5) * 4.5,
          y: 1.5 + Math.random() * 3.0,
          z: (Math.random() - 0.5) * 4.5,
        },
        age: 0,
        maxAge: 0.32,
      });
    }
  }

  private updateHitBursts(dt: number): void {
    for (let i = this.hitBursts.length - 1; i >= 0; i--) {
      const b = this.hitBursts[i];
      b.age += dt;
      if (b.age >= b.maxAge) {
        this.scene.remove(b.mesh);
        b.material.dispose();
        this.hitBursts.splice(i, 1);
      } else {
        b.velocity.y -= 9.8 * dt;
        b.mesh.position.x += b.velocity.x * dt;
        b.mesh.position.y += b.velocity.y * dt;
        b.mesh.position.z += b.velocity.z * dt;
        b.material.opacity = 1 - b.age / b.maxAge;
      }
    }
  }

  private spawnCashPickup(position: Vec3, amount: number): void {
    const id = `pickup_cash_${this.nextSpawnUid++}`;
    const group = new THREE.Group();
    group.position.set(position.x, position.y + 0.05, position.z);

    const billMat = this.getMaterial('#2eb872', 0.5, 0.15);
    const bandMat = this.getMaterial('#f4d35e', 0.35, 0.5);
    const ringMat = this.getMaterial('#38d399', 0.4, 0.1);

    const bill = new THREE.Mesh(this.pickupBillGeo, billMat);
    bill.position.set(0, 0.26, 0);
    bill.castShadow = true;

    const band = new THREE.Mesh(this.pickupBandGeo, bandMat);
    band.position.set(0, 0.26, 0);

    const ring = new THREE.Mesh(this.pickupRingGeo, ringMat);
    ring.position.set(0, 0.02, 0);

    group.add(bill, band, ring);
    this.scene.add(group);

    this.pickups.push({
      id,
      amount,
      position: { ...position },
      group,
      age: 0,
      maxAge: 35,
    });
  }

  private updatePickups(dt: number, playerPos: Vec3, playerAlive: boolean): void {
    for (let i = this.pickups.length - 1; i >= 0; i--) {
      const p = this.pickups[i];
      p.age += dt;

      if (p.age >= p.maxAge) {
        this.scene.remove(p.group);
        this.pickups.splice(i, 1);
        continue;
      }

      // Spin & bob bills
      const bill = p.group.children[0];
      const band = p.group.children[1];
      const bobY = 0.26 + Math.sin(p.age * 3.5) * 0.06;
      const rotY = p.age * 2.2;
      if (bill) {
        bill.position.y = bobY;
        bill.rotation.y = rotY;
      }
      if (band) {
        band.position.y = bobY;
        band.rotation.y = rotY;
      }

      if (playerAlive) {
        const collectRadius = this.latestPlayerVehicleId ? 2.4 : 1.75;
        const dist = Math.hypot(playerPos.x - p.position.x, playerPos.z - p.position.z);
        if (dist <= collectRadius) {
          this.callbacks.onPickupCollected?.({
            kind: 'cash',
            amount: p.amount,
            position: { ...p.position },
          });
          this.scene.remove(p.group);
          this.pickups.splice(i, 1);
        }
      }
    }
  }

  private isBlockedByVehicle(x: number, z: number, radius: number): boolean {
    for (const v of this.latestVehicles) {
      if (Math.hypot(x - v.position.x, z - v.position.z) < radius) {
        return true;
      }
    }
    return false;
  }

  private isPointOnSidewalk(x: number, z: number): boolean {
    for (const b of this.cityLayout.blocks) {
      const r = b.sidewalkRect;
      if (x >= r.minX && x <= r.maxX && z >= r.minZ && z <= r.maxZ) {
        if (b.district === 'park') return true;
        const ir = b.innerRect;
        if (x <= ir.minX || x >= ir.maxX || z <= ir.minZ || z >= ir.maxZ) {
          return true;
        }
        return true;
      }
    }
    for (const r of this.cityLayout.outerSidewalkRects) {
      if (x >= r.minX && x <= r.maxX && z >= r.minZ && z <= r.maxZ) {
        return true;
      }
    }
    return false;
  }

  private getGroundHeightAt(x: number, z: number): number {
    return this.isPointOnSidewalk(x, z) ? this.cityLayout.sidewalkHeight : 0;
  }

  private removeNpc(id: string): void {
    const npc = this.npcs.get(id);
    if (!npc) return;
    this.scene.remove(npc.rig.root);
    if (npc.rigidBody.isValid()) {
      this.physics.removeRigidBody(npc.rigidBody);
    }
    this.npcs.delete(id);
  }

  private toNpcInfo(npc: NpcRecord): NpcInfo {
    const pos = npc.rig.root.position;
    return {
      id: npc.id,
      kind: npc.kind,
      state: npc.state,
      position: { x: pos.x, y: pos.y, z: pos.z },
      yaw: npc.yaw,
      health: npc.health,
      maxHealth: npc.maxHealth,
      isAlive: npc.state !== 'dead',
    };
  }

  getNpcs(): NpcInfo[] {
    const out: NpcInfo[] = [];
    for (const npc of this.npcs.values()) {
      out.push(this.toNpcInfo(npc));
    }
    return out;
  }

  getNpcById(id: string): NpcInfo | undefined {
    const npc = this.npcs.get(id);
    return npc ? this.toNpcInfo(npc) : undefined;
  }

  getPoliceNpcs(): NpcInfo[] {
    const out: NpcInfo[] = [];
    for (const npc of this.npcs.values()) {
      if (npc.kind === 'police') {
        out.push(this.toNpcInfo(npc));
      }
    }
    return out;
  }

  getActivePoliceCount(): number {
    let count = 0;
    for (const npc of this.npcs.values()) {
      if (npc.kind === 'police' && npc.state !== 'dead') count++;
    }
    return count;
  }

  getAlertedPoliceCount(): number {
    let count = 0;
    for (const npc of this.npcs.values()) {
      if (
        npc.kind === 'police' &&
        npc.state !== 'dead' &&
        (npc.state === 'chase' || npc.state === 'attack' || npc.alerted)
      ) {
        count++;
      }
    }
    return count;
  }

  getPickups(): PickupDropEvent[] {
    return this.pickups.map((p) => ({
      id: p.id,
      kind: 'cash',
      amount: p.amount,
      position: { ...p.position },
    }));
  }

  getMinimapEntities(): MinimapEntity[] {
    const entities: MinimapEntity[] = [];
    for (const npc of this.npcs.values()) {
      if (npc.state === 'dead') continue;
      const p = npc.rig.root.position;
      entities.push({
        id: npc.id,
        type: npc.kind === 'police' ? 'police' : 'npc',
        x: p.x,
        z: p.z,
        yaw: npc.yaw,
        alert: npc.kind === 'police' && (npc.state === 'chase' || npc.state === 'attack'),
      });
    }
    for (const p of this.pickups) {
      entities.push({
        id: p.id,
        type: 'pickup',
        x: p.position.x,
        z: p.position.z,
      });
    }
    return entities;
  }

  private lerpAngle(a: number, b: number, t: number): number {
    let diff = b - a;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    return a + diff * t;
  }

  private hashString(str: string): number {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  dispose(): void {
    if (this.unsubscribeCollision) {
      this.unsubscribeCollision();
      this.unsubscribeCollision = null;
    }
    this.clearAllEntities();
    for (const geo of this.sharedGeometries) {
      geo.dispose();
    }
    this.sharedGeometries.length = 0;
    for (const mat of this.materialCache.values()) {
      mat.dispose();
    }
    this.materialCache.clear();
    this.muzzleFlashMat.dispose();
  }
}
