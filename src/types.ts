/**
 * Shared contracts, constants, and interfaces for the Miniature City Sandbox ("箱庭世界").
 *
 * COORDINATE & ORIENTATION CONVENTION (Three.js + Rapier3D right-handed Y-up):
 * - +X = East, -X = West, +Y = Up, +Z = South, -Z = North
 * - Entity local forward = +Z, local up = +Y, local left = +X
 * - Yaw angle (radians around +Y): yaw = 0 faces +Z (South);
 *   forward = (Math.sin(yaw), 0, Math.cos(yaw)), yaw = Math.atan2(dx, dz).
 * - Positive steering (+1) turns LEFT (+yaw, counter-clockwise when viewed from +Y).
 */

export interface Vec2 {
  x: number;
  z: number;
}

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface Quat {
  x: number;
  y: number;
  z: number;
  w: number;
}

export interface Rect2D {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

/**
 * 16-bit collision group membership flags used to compose Rapier InteractionGroups.
 * Packed 32-bit format: ((membership & 0xffff) << 16) | (filterMask & 0xffff)
 */
export const CollisionGroup = {
  NONE: 0,
  WORLD: 1 << 0,
  PLAYER: 1 << 1,
  VEHICLE: 1 << 2,
  PROP: 1 << 3,
  NPC: 1 << 4,
  SENSOR: 1 << 5,
  ALL: 0xffff,
} as const;

export type CollisionGroupBit = (typeof CollisionGroup)[keyof typeof CollisionGroup];

/**
 * Pack membership bits (high 16 bits) and filter mask bits (low 16 bits)
 * into a Rapier 32-bit InteractionGroups integer.
 */
export function makeCollisionGroups(membership: number, filterMask: number): number {
  return (((membership & 0xffff) << 16) | (filterMask & 0xffff)) >>> 0;
}

/**
 * Precomposed Rapier InteractionGroups for standard entity classes.
 */
export const CollisionGroups = {
  WORLD: makeCollisionGroups(
    CollisionGroup.WORLD,
    CollisionGroup.PLAYER | CollisionGroup.VEHICLE | CollisionGroup.PROP | CollisionGroup.NPC | CollisionGroup.SENSOR,
  ),
  PLAYER: makeCollisionGroups(
    CollisionGroup.PLAYER,
    CollisionGroup.WORLD | CollisionGroup.VEHICLE | CollisionGroup.PROP | CollisionGroup.NPC | CollisionGroup.SENSOR,
  ),
  VEHICLE: makeCollisionGroups(
    CollisionGroup.VEHICLE,
    CollisionGroup.WORLD | CollisionGroup.PLAYER | CollisionGroup.VEHICLE | CollisionGroup.PROP | CollisionGroup.NPC | CollisionGroup.SENSOR,
  ),
  PROP: makeCollisionGroups(
    CollisionGroup.PROP,
    CollisionGroup.WORLD | CollisionGroup.PLAYER | CollisionGroup.VEHICLE | CollisionGroup.PROP | CollisionGroup.NPC,
  ),
  NPC: makeCollisionGroups(
    CollisionGroup.NPC,
    CollisionGroup.WORLD | CollisionGroup.PLAYER | CollisionGroup.VEHICLE | CollisionGroup.PROP | CollisionGroup.NPC,
  ),
  SENSOR: makeCollisionGroups(
    CollisionGroup.SENSOR,
    CollisionGroup.PLAYER | CollisionGroup.VEHICLE | CollisionGroup.NPC,
  ),
  /** Raycast query mask that hits solid geometry, vehicles, props, and NPCs (for player weapons). */
  PLAYER_WEAPON_RAY: makeCollisionGroups(
    CollisionGroup.ALL,
    CollisionGroup.WORLD | CollisionGroup.VEHICLE | CollisionGroup.PROP | CollisionGroup.NPC,
  ),
  /** Raycast query mask that hits solid geometry, vehicles, props, and player (for police weapons). */
  POLICE_WEAPON_RAY: makeCollisionGroups(
    CollisionGroup.ALL,
    CollisionGroup.WORLD | CollisionGroup.VEHICLE | CollisionGroup.PROP | CollisionGroup.PLAYER,
  ),
  /** Raycast query mask for camera anti-clipping (static city geometry only). */
  CAMERA_RAY: makeCollisionGroups(CollisionGroup.ALL, CollisionGroup.WORLD),
  /** Raycast query mask for vehicle wheel suspension & AI obstacle checks. */
  VEHICLE_WHEEL_RAY: makeCollisionGroups(
    CollisionGroup.ALL,
    CollisionGroup.WORLD | CollisionGroup.PROP,
  ),
} as const;

export type EntityType = 'world' | 'prop' | 'vehicle' | 'npc' | 'player';

export interface EntityMetadata {
  entityType: EntityType;
  entityId: string;
  subType?: string;
  colliderHandle?: number;
  rigidBodyHandle?: number;
}

export type WeaponId = 'fists' | 'pistol' | 'smg' | 'shotgun';

export interface WeaponSpec {
  id: WeaponId;
  slot: 1 | 2 | 3 | 4;
  name: string;
  labelZh: string;
  damage: number;
  pellets: number;
  fireRate: number;
  automatic: boolean;
  range: number;
  spreadRad: number;
  otsSpreadRad: number;
  magSize: number;
  reserveMax: number;
  reloadTime: number;
  impulse: number;
  recoilKick: number;
}

export const WEAPON_ORDER: readonly WeaponId[] = ['fists', 'pistol', 'smg', 'shotgun'];

export const WEAPON_SPECS: Record<WeaponId, WeaponSpec> = {
  fists: {
    id: 'fists',
    slot: 1,
    name: 'Fists',
    labelZh: '拳頭',
    damage: 28,
    pellets: 1,
    fireRate: 2.4,
    automatic: false,
    range: 2.3,
    spreadRad: 0.04,
    otsSpreadRad: 0.02,
    magSize: 0,
    reserveMax: 0,
    reloadTime: 0,
    impulse: 7.5,
    recoilKick: 0.012,
  },
  pistol: {
    id: 'pistol',
    slot: 2,
    name: 'Pistol',
    labelZh: '手槍',
    damage: 34,
    pellets: 1,
    fireRate: 4.5,
    automatic: false,
    range: 95,
    spreadRad: 0.022,
    otsSpreadRad: 0.006,
    magSize: 12,
    reserveMax: 120,
    reloadTime: 1.25,
    impulse: 5.5,
    recoilKick: 0.022,
  },
  smg: {
    id: 'smg',
    slot: 3,
    name: 'SMG',
    labelZh: '衝鋒槍',
    damage: 19,
    pellets: 1,
    fireRate: 11.0,
    automatic: true,
    range: 75,
    spreadRad: 0.048,
    otsSpreadRad: 0.018,
    magSize: 30,
    reserveMax: 240,
    reloadTime: 1.55,
    impulse: 3.6,
    recoilKick: 0.013,
  },
  shotgun: {
    id: 'shotgun',
    slot: 4,
    name: 'Shotgun',
    labelZh: '霰彈槍',
    damage: 18,
    pellets: 8,
    fireRate: 1.25,
    automatic: false,
    range: 42,
    spreadRad: 0.095,
    otsSpreadRad: 0.055,
    magSize: 8,
    reserveMax: 64,
    reloadTime: 1.85,
    impulse: 5.0,
    recoilKick: 0.055,
  },
};

export interface WeaponState {
  activeWeapon: WeaponId;
  ammoInMag: Record<WeaponId, number>;
  ammoReserve: Record<WeaponId, number>;
  isReloading: boolean;
  reloadProgress: number;
  isAiming: boolean;
  spreadAngle: number;
}

export interface WeaponHitEvent {
  weaponId: WeaponId;
  shooterType: 'player' | 'npc';
  shooterId: string;
  targetType: EntityType | 'none';
  targetId: string;
  point: Vec3;
  normal: Vec3;
  direction: Vec3;
  damage: number;
  impulse: number;
  distance: number;
}

export type VehicleType = 'sedan' | 'sports' | 'taxi' | 'police';

export type VehicleDriverKind = 'player' | 'ai' | 'police' | null;

export interface VehicleSpec {
  type: VehicleType;
  name: string;
  labelZh: string;
  /** Half-extents of the physics chassis collider (width/2, height/2, length/2). */
  halfExtents: Vec3;
  mass: number;
  maxSpeedKmh: number;
  engineForce: number;
  brakeForce: number;
  maxSteerRad: number;
  wheelRadius: number;
  wheelWidth: number;
  wheelBaseHalf: number;
  trackHalf: number;
  suspensionRestLength: number;
  suspensionStiffness: number;
  suspensionDamping: number;
  lateralGrip: number;
  driftGrip: number;
  maxHealth: number;
}

export const VEHICLE_SPECS: Record<VehicleType, VehicleSpec> = {
  sedan: {
    type: 'sedan',
    name: 'Urban Sedan',
    labelZh: '城市轎車',
    halfExtents: { x: 0.96, y: 0.48, z: 2.18 },
    mass: 1350,
    maxSpeedKmh: 92,
    engineForce: 10500,
    brakeForce: 13500,
    maxSteerRad: 0.52,
    wheelRadius: 0.36,
    wheelWidth: 0.24,
    wheelBaseHalf: 1.38,
    trackHalf: 0.88,
    suspensionRestLength: 0.42,
    suspensionStiffness: 42000,
    suspensionDamping: 4800,
    lateralGrip: 11.5,
    driftGrip: 4.0,
    maxHealth: 100,
  },
  sports: {
    type: 'sports',
    name: 'Apex GT',
    labelZh: '超跑 GT',
    halfExtents: { x: 1.0, y: 0.42, z: 2.25 },
    mass: 1220,
    maxSpeedKmh: 128,
    engineForce: 14800,
    brakeForce: 15500,
    maxSteerRad: 0.56,
    wheelRadius: 0.35,
    wheelWidth: 0.28,
    wheelBaseHalf: 1.42,
    trackHalf: 0.92,
    suspensionRestLength: 0.38,
    suspensionStiffness: 48000,
    suspensionDamping: 5200,
    lateralGrip: 13.0,
    driftGrip: 4.5,
    maxHealth: 95,
  },
  taxi: {
    type: 'taxi',
    name: 'Metro Taxi',
    labelZh: '都會計程車',
    halfExtents: { x: 0.96, y: 0.5, z: 2.2 },
    mass: 1400,
    maxSpeedKmh: 88,
    engineForce: 10200,
    brakeForce: 13500,
    maxSteerRad: 0.54,
    wheelRadius: 0.36,
    wheelWidth: 0.24,
    wheelBaseHalf: 1.38,
    trackHalf: 0.88,
    suspensionRestLength: 0.42,
    suspensionStiffness: 42000,
    suspensionDamping: 4800,
    lateralGrip: 11.2,
    driftGrip: 4.2,
    maxHealth: 110,
  },
  police: {
    type: 'police',
    name: 'City Cruiser',
    labelZh: '特警巡邏車',
    halfExtents: { x: 0.98, y: 0.5, z: 2.24 },
    mass: 1450,
    maxSpeedKmh: 112,
    engineForce: 13600,
    brakeForce: 15000,
    maxSteerRad: 0.55,
    wheelRadius: 0.37,
    wheelWidth: 0.26,
    wheelBaseHalf: 1.4,
    trackHalf: 0.9,
    suspensionRestLength: 0.42,
    suspensionStiffness: 46000,
    suspensionDamping: 5100,
    lateralGrip: 12.6,
    driftGrip: 4.5,
    maxHealth: 135,
  },
};

export interface VehicleControlInput {
  /** -1 = full reverse/brake, 0 = coast, +1 = full throttle. */
  throttle: number;
  /** -1 = full right, 0 = straight, +1 = full left (+yaw). */
  steer: number;
  handbrake: boolean;
  hornOrSiren?: boolean;
}

export interface VehicleInfo {
  id: string;
  type: VehicleType;
  name: string;
  labelZh: string;
  position: Vec3;
  quaternion: Quat;
  yaw: number;
  velocity: Vec3;
  speedKmh: number;
  health: number;
  maxHealth: number;
  driver: VehicleDriverKind;
  sirenActive: boolean;
  headlightsOn: boolean;
  isDestroyed: boolean;
  isDrifting: boolean;
  entryPointLeft: Vec3;
  entryPointRight: Vec3;
}

export type NpcKind = 'civilian' | 'police';

export type NpcState =
  | 'walk'
  | 'crosswalk_wait'
  | 'flee'
  | 'chase'
  | 'attack'
  | 'knockdown'
  | 'dead';

export interface NpcInfo {
  id: string;
  kind: NpcKind;
  state: NpcState;
  position: Vec3;
  yaw: number;
  health: number;
  maxHealth: number;
  isAlive: boolean;
}

export type TrafficLightPhase = 'NS_GREEN' | 'NS_YELLOW' | 'EW_GREEN' | 'EW_YELLOW';

export type SignalColor = 'green' | 'yellow' | 'red';

export type PropKind = 'hydrant' | 'cone' | 'crate' | 'trash_bin' | 'barrier';

export type CrimeType =
  | 'assault'
  | 'carjack'
  | 'gunfire'
  | 'vehicle_destruction'
  | 'officer_down';

export interface WantedState {
  level: 0 | 1 | 2 | 3 | 4 | 5;
  progress: number;
  flashing: boolean;
  policeAlerted: boolean;
  cooldownRemaining: number;
  lastKnownPlayerPos: Vec3 | null;
}

export type MinimapEntityType =
  | 'vehicle'
  | 'police_car'
  | 'npc'
  | 'police'
  | 'pickup'
  | 'objective';

export interface MinimapEntity {
  id: string;
  type: MinimapEntityType;
  x: number;
  z: number;
  yaw?: number;
  alert?: boolean;
}

export interface GameStats {
  kills: number;
  carsHijacked: number;
  vehiclesDestroyed: number;
  distanceDrivenM: number;
  maxWantedReached: number;
  shotsFired: number;
}

export interface HudBanner {
  text: string;
  tone?: 'info' | 'warning' | 'wanted' | 'danger' | 'cash';
  duration?: number;
}

export interface HudState {
  started: boolean;
  health: number;
  maxHealth: number;
  armor: number;
  maxArmor: number;
  cash: number;
  wantedLevel: number;
  wantedProgress: number;
  wantedFlashing: boolean;
  activeWeapon: WeaponId;
  ammoInMag: number;
  ammoReserve: number;
  isReloading: boolean;
  reloadProgress: number;
  isAiming: boolean;
  crosshairSpread: number;
  inVehicle: boolean;
  vehicleSpeedKmh: number;
  vehicleName: string;
  vehicleHealth: number;
  vehicleMaxHealth: number;
  vehicleSirenActive: boolean;
  promptText: string | null;
  playerPos: Vec3;
  playerYaw: number;
  cameraYaw: number;
  minimapEntities: MinimapEntity[];
  gameOver: boolean;
  paused: boolean;
  soundMuted: boolean;
  kills: number;
  stats: GameStats;
}

export interface ExplosionEvent {
  origin: Vec3;
  radius: number;
  maxDamage: number;
  impulse: number;
  source: 'vehicle' | 'player' | 'world';
  sourceId?: string;
}

export interface CollisionImpactEvent {
  position: Vec3;
  speedDelta: number;
  entityA: EntityMetadata | null;
  entityB: EntityMetadata | null;
}

export interface PickupDropEvent {
  id: string;
  kind: 'cash' | 'health' | 'armor' | 'ammo';
  amount: number;
  position: Vec3;
}

export interface PickupCollectedEvent {
  kind: 'cash' | 'health' | 'armor' | 'ammo';
  amount: number;
  weaponId?: WeaponId;
  position: Vec3;
}

export interface SubsystemCallbacks {
  onWeaponFire?: (weaponId: WeaponId, shooterType: 'player' | 'npc', origin: Vec3) => void;
  onWeaponHit?: (hit: WeaponHitEvent) => void;
  onWeaponEmpty?: (weaponId: WeaponId) => void;
  onWeaponReload?: (weaponId: WeaponId) => void;
  onExplosion?: (event: ExplosionEvent) => void;
  onVehicleImpact?: (event: CollisionImpactEvent) => void;
  onCrime?: (crime: CrimeType, position: Vec3, victimId?: string) => void;
  onNpcKilled?: (npc: NpcInfo, killerType: 'player' | 'vehicle' | 'explosion', dropPos: Vec3) => void;
  onPlayerDamaged?: (amount: number, sourceType: 'npc' | 'vehicle' | 'explosion' | 'fall', sourcePos?: Vec3) => void;
  onPickupCollected?: (event: PickupCollectedEvent) => void;
  onWantedChanged?: (prevLevel: number, nextLevel: number, state: WantedState) => void;
  onBanner?: (banner: HudBanner) => void;
}
