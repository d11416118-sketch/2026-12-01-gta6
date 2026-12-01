import RAPIER from '@dimforge/rapier3d-compat';
import {
  CollisionGroups,
  EntityMetadata,
  EntityType,
  Vec3,
} from '../types';

export { RAPIER };

export interface StaticBoxOptions {
  rotationY?: number;
  friction?: number;
  restitution?: number;
  collisionGroups?: number;
  entityType?: EntityType;
  entityId?: string;
  subType?: string;
  isSensor?: boolean;
}

export interface DynamicBoxOptions {
  mass?: number;
  density?: number;
  friction?: number;
  restitution?: number;
  linearDamping?: number;
  angularDamping?: number;
  collisionGroups?: number;
  ccd?: boolean;
  rotationY?: number;
  entityType?: EntityType;
  entityId?: string;
  subType?: string;
  activeEvents?: RAPIER.ActiveEvents;
}

export interface RaycastOptions {
  solid?: boolean;
  filterFlags?: RAPIER.QueryFilterFlags;
  collisionGroups?: number;
  excludeCollider?: RAPIER.Collider;
  excludeRigidBody?: RAPIER.RigidBody;
  excludeEntityTypes?: readonly EntityType[];
  excludeEntityIds?: readonly string[];
  predicate?: (collider: RAPIER.Collider, meta: EntityMetadata | undefined) => boolean;
}

export interface RaycastHitResult {
  distance: number;
  point: Vec3;
  normal: Vec3;
  collider: RAPIER.Collider;
  colliderHandle: number;
  entity: EntityMetadata | null;
}

export interface RadialHitEntry {
  collider: RAPIER.Collider;
  rigidBody: RAPIER.RigidBody | null;
  entity: EntityMetadata | null;
  distance: number;
}

export type CollisionListener = (
  handle1: number,
  handle2: number,
  started: boolean,
  meta1: EntityMetadata | undefined,
  meta2: EntityMetadata | undefined,
) => void;

export type ContactForceListener = (
  handle1: number,
  handle2: number,
  totalForceMagnitude: number,
  maxForceMagnitude: number,
  maxForceDirection: Vec3,
  meta1: EntityMetadata | undefined,
  meta2: EntityMetadata | undefined,
) => void;

let rapierInitialized = false;

export async function ensureRapierInit(): Promise<void> {
  if (!rapierInitialized) {
    await RAPIER.init();
    rapierInitialized = true;
  }
}

export class PhysicsWorld {
  readonly world: RAPIER.World;
  readonly eventQueue: RAPIER.EventQueue;
  readonly fixedTimestep = 1 / 60;
  readonly gravityY: number;

  private accumulator = 0;
  private readonly colliderMeta = new Map<number, EntityMetadata>();
  private readonly collisionListeners = new Set<CollisionListener>();
  private readonly contactForceListeners = new Set<ContactForceListener>();

  private constructor(gravity: Vec3) {
    this.gravityY = gravity.y;
    this.world = new RAPIER.World(gravity);
    this.world.timestep = this.fixedTimestep;
    this.eventQueue = new RAPIER.EventQueue(true);
  }

  static async create(gravity: Vec3 = { x: 0, y: -9.81, z: 0 }): Promise<PhysicsWorld> {
    await ensureRapierInit();
    return new PhysicsWorld(gravity);
  }

  /**
   * Advances physics using a fixed 1/60s timestep accumulator.
   * Calls `onFixedStep(fixedDt)` right before each physics sub-step (for vehicle/force updates).
   * Returns the number of fixed sub-steps executed.
   */
  step(frameDeltaSeconds: number, onFixedStep?: (fixedDt: number) => void): number {
    const clampedDelta = Math.min(Math.max(frameDeltaSeconds, 0), 0.1);
    this.accumulator += clampedDelta;

    let steps = 0;
    const maxSubsteps = 5;

    while (this.accumulator >= this.fixedTimestep && steps < maxSubsteps) {
      if (onFixedStep) {
        onFixedStep(this.fixedTimestep);
      }
      this.world.step(this.eventQueue);
      this.dispatchEvents();
      this.accumulator -= this.fixedTimestep;
      steps++;
    }

    if (steps === maxSubsteps) {
      this.accumulator = 0;
    }

    return steps;
  }

  /**
   * Executes a single fixed simulation step immediately.
   */
  stepOnce(): void {
    this.world.step(this.eventQueue);
    this.dispatchEvents();
  }

  onCollision(listener: CollisionListener): () => void {
    this.collisionListeners.add(listener);
    return () => this.collisionListeners.delete(listener);
  }

  onContactForce(listener: ContactForceListener): () => void {
    this.contactForceListeners.add(listener);
    return () => this.contactForceListeners.delete(listener);
  }

  private dispatchEvents(): void {
    if (this.collisionListeners.size > 0) {
      this.eventQueue.drainCollisionEvents((h1, h2, started) => {
        const meta1 = this.colliderMeta.get(h1);
        const meta2 = this.colliderMeta.get(h2);
        for (const listener of this.collisionListeners) {
          listener(h1, h2, started, meta1, meta2);
        }
      });
    } else {
      this.eventQueue.drainCollisionEvents(() => {});
    }

    if (this.contactForceListeners.size > 0) {
      this.eventQueue.drainContactForceEvents((ev) => {
        const h1 = ev.collider1();
        const h2 = ev.collider2();
        const totalMag = ev.totalForceMagnitude();
        const maxMag = ev.maxForceMagnitude();
        const dir = ev.maxForceDirection();
        const meta1 = this.colliderMeta.get(h1);
        const meta2 = this.colliderMeta.get(h2);
        for (const listener of this.contactForceListeners) {
          listener(h1, h2, totalMag, maxMag, { x: dir.x, y: dir.y, z: dir.z }, meta1, meta2);
        }
      });
    } else {
      this.eventQueue.drainContactForceEvents(() => {});
    }
  }

  registerCollider(collider: RAPIER.Collider, meta: EntityMetadata): void {
    const parent = collider.parent();
    this.colliderMeta.set(collider.handle, {
      ...meta,
      colliderHandle: collider.handle,
      rigidBodyHandle: parent ? parent.handle : meta.rigidBodyHandle,
    });
  }

  unregisterCollider(colliderHandle: number): void {
    this.colliderMeta.delete(colliderHandle);
  }

  getEntityByColliderHandle(handle: number): EntityMetadata | undefined {
    return this.colliderMeta.get(handle);
  }

  getEntityByCollider(collider: RAPIER.Collider): EntityMetadata | undefined {
    return this.colliderMeta.get(collider.handle);
  }

  /**
   * Creates a thick static ground box whose top surface sits at `y` (default 0).
   */
  createGroundPlane(
    sizeX: number,
    sizeZ: number,
    y = 0,
    options: { friction?: number; restitution?: number; entityId?: string } = {},
  ): RAPIER.Collider {
    const halfThickness = 0.5;
    return this.createStaticBox(
      { x: 0, y: y - halfThickness, z: 0 },
      { x: sizeX * 0.5, y: halfThickness, z: sizeZ * 0.5 },
      {
        friction: options.friction ?? 0.9,
        restitution: options.restitution ?? 0.05,
        collisionGroups: CollisionGroups.WORLD,
        entityType: 'world',
        entityId: options.entityId ?? 'ground',
        subType: 'ground',
      },
    );
  }

  /**
   * Creates a static box collider attached to a fixed rigid body and registers its entity metadata.
   */
  createStaticBox(
    center: Vec3,
    halfExtents: Vec3,
    options: StaticBoxOptions = {},
  ): RAPIER.Collider {
    const bodyDesc = RAPIER.RigidBodyDesc.fixed().setTranslation(center.x, center.y, center.z);
    if (options.rotationY) {
      const half = options.rotationY * 0.5;
      bodyDesc.setRotation({ x: 0, y: Math.sin(half), z: 0, w: Math.cos(half) });
    }
    const body = this.world.createRigidBody(bodyDesc);

    const colDesc = RAPIER.ColliderDesc.cuboid(halfExtents.x, halfExtents.y, halfExtents.z)
      .setFriction(options.friction ?? 0.75)
      .setRestitution(options.restitution ?? 0.05)
      .setCollisionGroups(options.collisionGroups ?? CollisionGroups.WORLD);

    if (options.isSensor) {
      colDesc.setSensor(true);
    }

    const collider = this.world.createCollider(colDesc, body);
    this.registerCollider(collider, {
      entityType: options.entityType ?? 'world',
      entityId: options.entityId ?? `static_box_${collider.handle}`,
      subType: options.subType,
    });
    return collider;
  }

  /**
   * Creates a static cylinder collider attached to a fixed rigid body and registers its entity metadata.
   */
  createStaticCylinder(
    center: Vec3,
    halfHeight: number,
    radius: number,
    options: StaticBoxOptions = {},
  ): RAPIER.Collider {
    const bodyDesc = RAPIER.RigidBodyDesc.fixed().setTranslation(center.x, center.y, center.z);
    const body = this.world.createRigidBody(bodyDesc);

    const colDesc = RAPIER.ColliderDesc.cylinder(halfHeight, radius)
      .setFriction(options.friction ?? 0.7)
      .setRestitution(options.restitution ?? 0.05)
      .setCollisionGroups(options.collisionGroups ?? CollisionGroups.WORLD);

    const collider = this.world.createCollider(colDesc, body);
    this.registerCollider(collider, {
      entityType: options.entityType ?? 'world',
      entityId: options.entityId ?? `static_cyl_${collider.handle}`,
      subType: options.subType,
    });
    return collider;
  }

  /**
   * Creates a dynamic box rigid body + collider and registers it in the entity metadata map.
   */
  createDynamicBox(
    center: Vec3,
    halfExtents: Vec3,
    options: DynamicBoxOptions = {},
  ): { rigidBody: RAPIER.RigidBody; collider: RAPIER.Collider } {
    const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
      .setTranslation(center.x, center.y, center.z)
      .setLinearDamping(options.linearDamping ?? 0.15)
      .setAngularDamping(options.angularDamping ?? 0.25)
      .setCcdEnabled(options.ccd ?? false);

    if (options.rotationY) {
      const half = options.rotationY * 0.5;
      bodyDesc.setRotation({ x: 0, y: Math.sin(half), z: 0, w: Math.cos(half) });
    }

    const rigidBody = this.world.createRigidBody(bodyDesc);
    const colDesc = RAPIER.ColliderDesc.cuboid(halfExtents.x, halfExtents.y, halfExtents.z)
      .setFriction(options.friction ?? 0.65)
      .setRestitution(options.restitution ?? 0.15)
      .setCollisionGroups(options.collisionGroups ?? CollisionGroups.PROP);

    if (options.mass !== undefined) {
      colDesc.setMass(options.mass);
    } else if (options.density !== undefined) {
      colDesc.setDensity(options.density);
    }

    if (options.activeEvents !== undefined) {
      colDesc.setActiveEvents(options.activeEvents);
    }

    const collider = this.world.createCollider(colDesc, rigidBody);
    this.registerCollider(collider, {
      entityType: options.entityType ?? 'prop',
      entityId: options.entityId ?? `dyn_box_${collider.handle}`,
      subType: options.subType,
    });
    return { rigidBody, collider };
  }

  /**
   * Removes a collider and cleans up its metadata registry entry.
   */
  removeCollider(collider: RAPIER.Collider, wakeUp = true): void {
    this.unregisterCollider(collider.handle);
    this.world.removeCollider(collider, wakeUp);
  }

  /**
   * Removes a rigid body along with all attached colliders and cleans up metadata entries.
   */
  removeRigidBody(body: RAPIER.RigidBody): void {
    const numColliders = body.numColliders();
    for (let i = 0; i < numColliders; i++) {
      const col = body.collider(i);
      if (col) {
        this.unregisterCollider(col.handle);
      }
    }
    this.world.removeRigidBody(body);
  }

  /**
   * Casts a ray and returns the closest hit + surface normal + entity metadata.
   */
  raycast(
    origin: Vec3,
    direction: Vec3,
    maxDistance: number,
    options: RaycastOptions = {},
  ): RaycastHitResult | null {
    const len = Math.hypot(direction.x, direction.y, direction.z);
    if (len < 1e-6 || maxDistance <= 0) return null;

    const dir = { x: direction.x / len, y: direction.y / len, z: direction.z / len };
    const ray = new RAPIER.Ray(origin, dir);

    const excludeTypes = options.excludeEntityTypes ? new Set(options.excludeEntityTypes) : null;
    const excludeIds = options.excludeEntityIds ? new Set(options.excludeEntityIds) : null;
    const hasCustomPredicate = Boolean(excludeTypes || excludeIds || options.predicate);

    const filterPredicate = hasCustomPredicate
      ? (collider: RAPIER.Collider) => {
          const meta = this.colliderMeta.get(collider.handle);
          if (excludeTypes && meta && excludeTypes.has(meta.entityType)) {
            return false;
          }
          if (excludeIds && meta && excludeIds.has(meta.entityId)) {
            return false;
          }
          if (options.predicate && !options.predicate(collider, meta)) {
            return false;
          }
          return true;
        }
      : undefined;

    const hit = this.world.castRayAndGetNormal(
      ray,
      maxDistance,
      options.solid ?? true,
      options.filterFlags ?? RAPIER.QueryFilterFlags.EXCLUDE_SENSORS,
      options.collisionGroups,
      options.excludeCollider,
      options.excludeRigidBody,
      filterPredicate,
    );

    if (!hit) return null;

    const dist = hit.timeOfImpact;
    const point: Vec3 = {
      x: origin.x + dir.x * dist,
      y: origin.y + dir.y * dist,
      z: origin.z + dir.z * dist,
    };

    return {
      distance: dist,
      point,
      normal: { x: hit.normal.x, y: hit.normal.y, z: hit.normal.z },
      collider: hit.collider,
      colliderHandle: hit.collider.handle,
      entity: this.colliderMeta.get(hit.collider.handle) ?? null,
    };
  }

  /**
   * Queries dynamic/world colliders within `radius` of `origin` and applies radial explosion impulses
   * to dynamic rigid bodies. Returns deduplicated entity hits sorted by distance.
   */
  applyRadialExplosion(
    origin: Vec3,
    radius: number,
    maxImpulse: number,
    excludeEntityIds?: readonly string[],
  ): RadialHitEntry[] {
    if (radius <= 0) return [];
    const excludeSet = excludeEntityIds ? new Set(excludeEntityIds) : null;
    const seenBodies = new Set<number>();
    const results: RadialHitEntry[] = [];

    const half = { x: radius, y: radius, z: radius };
    this.world.collidersWithAabbIntersectingAabb(origin, half, (collider) => {
      if (collider.isSensor()) return true;
      const meta = this.colliderMeta.get(collider.handle) ?? null;
      if (excludeSet && meta && excludeSet.has(meta.entityId)) return true;

      const pos = collider.translation();
      const dx = pos.x - origin.x;
      const dy = pos.y - origin.y;
      const dz = pos.z - origin.z;
      const dist = Math.hypot(dx, dy, dz);
      if (dist > radius) return true;

      const body = collider.parent();
      if (body && body.isDynamic() && !seenBodies.has(body.handle)) {
        seenBodies.add(body.handle);
        const falloff = 1 - dist / radius;
        const safeLen = Math.max(dist, 0.25);
        const mag = maxImpulse * falloff;
        body.applyImpulse(
          {
            x: (dx / safeLen) * mag,
            y: Math.max(0.35, dy / safeLen + 0.45) * mag,
            z: (dz / safeLen) * mag,
          },
          true,
        );
      }

      results.push({ collider, rigidBody: body, entity: meta, distance: dist });
      return true;
    });

    results.sort((a, b) => a.distance - b.distance);
    return results;
  }

  dispose(): void {
    this.collisionListeners.clear();
    this.contactForceListeners.clear();
    this.colliderMeta.clear();
    this.eventQueue.free();
    this.world.free();
  }
}
