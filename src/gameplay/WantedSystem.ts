import { PhysicsWorld } from '../core/PhysicsWorld';
import {
  CollisionGroups,
  CrimeType,
  NpcInfo,
  SubsystemCallbacks,
  Vec3,
  VehicleInfo,
  WantedState,
} from '../types';
import { CityLayout, SidewalkNode } from '../world/CityLayout';

export interface WantedDispatchCallbacks {
  /** Spawn a pursuing foot police officer at the given sidewalk/road point. */
  spawnPoliceOfficer?: (position: Vec3, yaw: number) => void;
  /** Deploy 1-2 police officers from an arrived police cruiser. */
  deployOfficersFromCruiser?: (
    cruiserPos: Vec3,
    cruiserYaw: number,
    count: number,
    cruiserId: string,
  ) => void;
  /** Spawn a pursuing police cruiser with sirens active at a nearby road node. */
  spawnPoliceCruiser?: (position: Vec3, yaw: number, nodeId: string) => string | void;
  /** Keep pursuing NPCs and police vehicles synced with current wanted level and target position. */
  syncPoliceTargets?: (wantedLevel: number, lastKnownPos: Vec3 | null, playerPos: Vec3) => void;
  /** Stand down police units when wanted level clears back to 0. */
  clearPoliceAlert?: () => void;
}

export interface WantedUpdateContext {
  playerPos: Vec3;
  playerAlive: boolean;
  playerInVehicle?: boolean;
  policeNpcs?: readonly NpcInfo[];
  policeVehicles?: readonly VehicleInfo[];
  hasPoliceLineOfSight?: boolean;
}

interface EscalationTier {
  maxFootCops: number;
  maxCruisers: number;
  spawnInterval: number;
}

const LEVEL_THRESHOLDS: readonly number[] = [0, 25, 90, 180, 300, 430];
const MAX_HEAT = 520;
const COOLDOWN_SECONDS: readonly number[] = [0, 12, 18, 24, 30, 38];

const ESCALATION_TIERS: Record<1 | 2 | 3 | 4 | 5, EscalationTier> = {
  1: { maxFootCops: 3, maxCruisers: 0, spawnInterval: 8.5 },
  2: { maxFootCops: 4, maxCruisers: 1, spawnInterval: 7.0 },
  3: { maxFootCops: 6, maxCruisers: 2, spawnInterval: 5.2 },
  4: { maxFootCops: 8, maxCruisers: 3, spawnInterval: 3.8 },
  5: { maxFootCops: 10, maxCruisers: 4, spawnInterval: 2.8 },
};

export class WantedSystem {
  private readonly cityLayout: CityLayout;
  private readonly callbacks: SubsystemCallbacks;
  private readonly physics: PhysicsWorld | null;
  private dispatch: WantedDispatchCallbacks;

  private level: 0 | 1 | 2 | 3 | 4 | 5 = 0;
  private heat = 0;
  private flashing = false;
  private policeAlerted = false;
  private cooldownRemaining = 0;
  private lastKnownPlayerPos: Vec3 | null = null;

  private timeOutOfSight = 0;
  private timeSinceCrime = 0;
  private gunfireCooldown = 0;
  private spawnTimer = 1.0;
  private readonly victimCrimeCooldowns = new Map<string, number>();
  private readonly cruiserDeployCooldowns = new Map<string, number>();

  private lastPolicePositions: Vec3[] = [];

  constructor(
    cityLayout: CityLayout,
    callbacks: SubsystemCallbacks = {},
    dispatch: WantedDispatchCallbacks = {},
    physics: PhysicsWorld | null = null,
  ) {
    this.cityLayout = cityLayout;
    this.callbacks = callbacks;
    this.dispatch = dispatch;
    this.physics = physics;
  }

  setDispatchCallbacks(dispatch: WantedDispatchCallbacks): void {
    this.dispatch = dispatch;
  }

  /**
   * Records a player crime and escalates wanted heat / stars accordingly.
   */
  reportCrime(
    crime: CrimeType,
    position: Vec3,
    victimId?: string,
    extra?: { isPoliceVehicle?: boolean },
  ): void {
    // Rate-limit rapid multi-hit crime spam (e.g. automatic gunfire or shotgun pellets)
    if (crime === 'gunfire') {
      if (this.gunfireCooldown > 0) return;
      this.gunfireCooldown = 0.55;
    } else if (victimId && crime === 'assault') {
      const prevCooldown = this.victimCrimeCooldowns.get(victimId) ?? 0;
      if (prevCooldown > 0) return;
      this.victimCrimeCooldowns.set(victimId, 0.45);
    }

    const prevLevel = this.level;
    this.timeSinceCrime = 0;

    let heatGain = 0;
    let minLevel: 0 | 1 | 2 | 3 | 4 | 5 = 0;

    switch (crime) {
      case 'gunfire': {
        const nearPolice = this.isNearAnyPolice(position, 36);
        heatGain = nearPolice ? 22 : 14;
        break;
      }
      case 'assault':
        heatGain = 28;
        minLevel = 1;
        break;
      case 'carjack':
        heatGain = extra?.isPoliceVehicle ? 65 : 35;
        minLevel = extra?.isPoliceVehicle ? 2 : 1;
        break;
      case 'vehicle_destruction':
        heatGain = 65;
        minLevel = 2;
        break;
      case 'officer_down':
        heatGain = 95;
        minLevel = 2;
        break;
    }

    this.heat = Math.min(MAX_HEAT, this.heat + heatGain);
    if (minLevel > 0 && this.heat < LEVEL_THRESHOLDS[minLevel]) {
      this.heat = LEVEL_THRESHOLDS[minLevel];
    }

    const nextLevel = this.computeLevelFromHeat(this.heat);
    this.level = nextLevel;

    if (nextLevel > 0) {
      this.lastKnownPlayerPos = { ...position };
      this.flashing = false;
      this.policeAlerted = true;
      this.timeOutOfSight = 0;
      this.cooldownRemaining = COOLDOWN_SECONDS[nextLevel];

      if (prevLevel === 0) {
        // Trigger immediate first response wave
        this.spawnTimer = 0.6;
      }
    }

    if (nextLevel !== prevLevel) {
      const state = this.getState();
      this.callbacks.onWantedChanged?.(prevLevel, nextLevel, state);
      if (nextLevel > prevLevel) {
        const stars = '★'.repeat(nextLevel);
        this.callbacks.onBanner?.({
          text: `通緝等級提升 ${stars}`,
          tone: 'wanted',
          duration: 2.6,
        });
      }
    }
  }

  /**
   * Advances evasion cooldown, line-of-sight detection, and police dispatch requests.
   */
  update(dt: number, context: WantedUpdateContext): WantedState {
    const clampedDt = Math.min(Math.max(dt, 0), 0.1);
    this.timeSinceCrime += clampedDt;
    if (this.gunfireCooldown > 0) {
      this.gunfireCooldown = Math.max(0, this.gunfireCooldown - clampedDt);
    }

    for (const [id, cd] of this.victimCrimeCooldowns) {
      if (cd - clampedDt <= 0) {
        this.victimCrimeCooldowns.delete(id);
      } else {
        this.victimCrimeCooldowns.set(id, cd - clampedDt);
      }
    }

    for (const [id, cd] of this.cruiserDeployCooldowns) {
      if (cd - clampedDt <= 0) {
        this.cruiserDeployCooldowns.delete(id);
      } else {
        this.cruiserDeployCooldowns.set(id, cd - clampedDt);
      }
    }

    // Cache police positions for gunfire proximity checks
    this.lastPolicePositions = [];
    if (context.policeNpcs) {
      for (const npc of context.policeNpcs) {
        if (npc.isAlive && npc.kind === 'police') {
          this.lastPolicePositions.push(npc.position);
        }
      }
    }
    if (context.policeVehicles) {
      for (const v of context.policeVehicles) {
        if (!v.isDestroyed && v.type === 'police') {
          this.lastPolicePositions.push(v.position);
        }
      }
    }

    if (this.level === 0) {
      if (this.heat > 0 && this.timeSinceCrime > 3.5) {
        this.heat = Math.max(0, this.heat - clampedDt * 6.0);
      }
      this.flashing = false;
      this.policeAlerted = false;
      this.cooldownRemaining = 0;
      return this.getState();
    }

    if (!context.playerAlive) {
      this.flashing = false;
      return this.getState();
    }

    const hasContact = this.detectPoliceContact(context);
    if (hasContact) {
      this.lastKnownPlayerPos = { ...context.playerPos };
      this.flashing = false;
      this.policeAlerted = true;
      this.timeOutOfSight = 0;
      this.cooldownRemaining = COOLDOWN_SECONDS[this.level];
    } else {
      this.timeOutOfSight += clampedDt;
      this.flashing = this.timeOutOfSight >= 1.25;
      this.cooldownRemaining = Math.max(0, this.cooldownRemaining - clampedDt);

      if (this.cooldownRemaining <= 0) {
        const prevLevel = this.level;
        this.level = 0;
        this.heat = 0;
        this.flashing = false;
        this.policeAlerted = false;
        this.timeOutOfSight = 0;
        this.lastKnownPlayerPos = null;
        this.cruiserDeployCooldowns.clear();

        this.dispatch.clearPoliceAlert?.();
        const clearedState = this.getState();
        this.callbacks.onWantedChanged?.(prevLevel, 0, clearedState);
        this.callbacks.onBanner?.({
          text: '已擺脫警方追緝',
          tone: 'info',
          duration: 2.5,
        });
        return clearedState;
      }
    }

    // Keep pursuing police synced & coordinate escalations
    this.dispatch.syncPoliceTargets?.(
      this.level,
      this.lastKnownPlayerPos ?? context.playerPos,
      context.playerPos,
    );
    this.coordinateEscalation(clampedDt, context);

    return this.getState();
  }

  private coordinateEscalation(dt: number, context: WantedUpdateContext): void {
    if (this.level === 0) return;
    const tier = ESCALATION_TIERS[this.level];

    const aliveFootCops = (context.policeNpcs ?? []).filter(
      (n) => n.isAlive && n.kind === 'police',
    );
    const activeCruisers = (context.policeVehicles ?? []).filter(
      (v) => !v.isDestroyed && v.type === 'police' && (v.driver === 'police' || v.sirenActive),
    );

    let footCopCount = aliveFootCops.length;
    const targetPos = this.lastKnownPlayerPos ?? context.playerPos;

    // Deploy officers from police cruisers that closed in on the player
    if (this.level >= 2 && this.dispatch.deployOfficersFromCruiser) {
      for (const cruiser of activeCruisers) {
        if (this.cruiserDeployCooldowns.has(cruiser.id)) continue;
        if (footCopCount >= tier.maxFootCops) break;

        const dist = Math.hypot(
          cruiser.position.x - targetPos.x,
          cruiser.position.z - targetPos.z,
        );
        if (dist <= 20 && cruiser.speedKmh <= 28) {
          const count = this.level >= 3 && footCopCount + 2 <= tier.maxFootCops ? 2 : 1;
          this.dispatch.deployOfficersFromCruiser(
            cruiser.position,
            cruiser.yaw,
            count,
            cruiser.id,
          );
          this.cruiserDeployCooldowns.set(cruiser.id, 22);
          footCopCount += count;
        }
      }
    }

    // Periodic reinforcement spawns
    this.spawnTimer -= dt;
    if (this.spawnTimer > 0) return;
    this.spawnTimer = tier.spawnInterval;

    if (
      this.level >= 2 &&
      activeCruisers.length < tier.maxCruisers &&
      this.dispatch.spawnPoliceCruiser
    ) {
      const spawn = this.cityLayout.getPoliceSpawnNear(
        context.playerPos.x,
        context.playerPos.z,
        40,
        88,
      );
      this.dispatch.spawnPoliceCruiser(spawn.position, spawn.yaw, spawn.nodeId);
    }

    if (footCopCount < tier.maxFootCops && this.dispatch.spawnPoliceOfficer) {
      const node = this.pickPoliceFootSpawn(context.playerPos, 30, 62);
      if (node) {
        const yawToPlayer = Math.atan2(
          context.playerPos.x - node.x,
          context.playerPos.z - node.z,
        );
        this.dispatch.spawnPoliceOfficer(
          { x: node.x, y: node.y + 0.05, z: node.z },
          yawToPlayer,
        );
      }
    }
  }

  private detectPoliceContact(context: WantedUpdateContext): boolean {
    if (context.hasPoliceLineOfSight) return true;

    const p = context.playerPos;

    if (context.policeNpcs) {
      for (const cop of context.policeNpcs) {
        if (!cop.isAlive || cop.kind !== 'police') continue;
        const dist = Math.hypot(p.x - cop.position.x, p.z - cop.position.z);
        if (dist <= 12) return true;
        if (dist <= 46 && this.hasUnobstructedSight(cop.position, p, 1.45)) {
          return true;
        }
      }
    }

    if (context.policeVehicles) {
      for (const cruiser of context.policeVehicles) {
        if (cruiser.isDestroyed || cruiser.type !== 'police') continue;
        if (cruiser.driver !== 'police' && !cruiser.sirenActive) continue;
        const dist = Math.hypot(p.x - cruiser.position.x, p.z - cruiser.position.z);
        if (dist <= 15) return true;
        if (dist <= 56 && this.hasUnobstructedSight(cruiser.position, p, 1.35)) {
          return true;
        }
      }
    }

    return false;
  }

  private hasUnobstructedSight(from: Vec3, to: Vec3, eyeHeight: number): boolean {
    if (!this.physics) return true;
    const origin: Vec3 = { x: from.x, y: from.y + eyeHeight, z: from.z };
    const target: Vec3 = { x: to.x, y: to.y + 1.1, z: to.z };
    const dx = target.x - origin.x;
    const dy = target.y - origin.y;
    const dz = target.z - origin.z;
    const dist = Math.hypot(dx, dy, dz);
    if (dist < 0.3) return true;

    const hit = this.physics.raycast(origin, { x: dx, y: dy, z: dz }, dist - 0.4, {
      collisionGroups: CollisionGroups.CAMERA_RAY,
    });
    return hit === null;
  }

  private pickPoliceFootSpawn(
    playerPos: Vec3,
    minDist: number,
    maxDist: number,
  ): SidewalkNode | null {
    const candidates = this.cityLayout.sidewalkNodes.filter((n) => {
      if (n.id.includes('ring')) return false;
      const d = Math.hypot(n.x - playerPos.x, n.z - playerPos.z);
      return d >= minDist && d <= maxDist;
    });
    if (candidates.length > 0) {
      return candidates[Math.floor(Math.random() * candidates.length)];
    }
    return this.cityLayout.nearestSidewalkNode(playerPos.x + 35, playerPos.z + 35);
  }

  private isNearAnyPolice(position: Vec3, radius: number): boolean {
    const rSq = radius * radius;
    for (const p of this.lastPolicePositions) {
      const dx = p.x - position.x;
      const dz = p.z - position.z;
      if (dx * dx + dz * dz <= rSq) return true;
    }
    return false;
  }

  private computeLevelFromHeat(heat: number): 0 | 1 | 2 | 3 | 4 | 5 {
    if (heat >= LEVEL_THRESHOLDS[5]) return 5;
    if (heat >= LEVEL_THRESHOLDS[4]) return 4;
    if (heat >= LEVEL_THRESHOLDS[3]) return 3;
    if (heat >= LEVEL_THRESHOLDS[2]) return 2;
    if (heat >= LEVEL_THRESHOLDS[1]) return 1;
    return 0;
  }

  getProgress(): number {
    if (this.level >= 5) return 1;
    const low = LEVEL_THRESHOLDS[this.level];
    const high = LEVEL_THRESHOLDS[this.level + 1];
    if (high <= low) return 0;
    return Math.max(0, Math.min(1, (this.heat - low) / (high - low)));
  }

  getWantedLevel(): 0 | 1 | 2 | 3 | 4 | 5 {
    return this.level;
  }

  isFlashing(): boolean {
    return this.flashing;
  }

  getLastKnownPlayerPos(): Vec3 | null {
    return this.lastKnownPlayerPos ? { ...this.lastKnownPlayerPos } : null;
  }

  getState(): WantedState {
    return {
      level: this.level,
      progress: this.getProgress(),
      flashing: this.flashing,
      policeAlerted: this.policeAlerted,
      cooldownRemaining: this.cooldownRemaining,
      lastKnownPlayerPos: this.lastKnownPlayerPos ? { ...this.lastKnownPlayerPos } : null,
    };
  }

  reset(): void {
    const prevLevel = this.level;
    this.level = 0;
    this.heat = 0;
    this.flashing = false;
    this.policeAlerted = false;
    this.cooldownRemaining = 0;
    this.lastKnownPlayerPos = null;
    this.timeOutOfSight = 0;
    this.timeSinceCrime = 0;
    this.gunfireCooldown = 0;
    this.spawnTimer = 1.0;
    this.victimCrimeCooldowns.clear();
    this.cruiserDeployCooldowns.clear();
    this.dispatch.clearPoliceAlert?.();
    if (prevLevel !== 0) {
      this.callbacks.onWantedChanged?.(prevLevel, 0, this.getState());
    }
  }
}
