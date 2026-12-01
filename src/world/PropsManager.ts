import * as THREE from 'three';
import {
  CollisionGroups,
  ExplosionEvent,
  PropKind,
  Quat,
  SubsystemCallbacks,
  Vec3,
  WeaponHitEvent,
} from '../types';
import { CityLayout, PropSpawnDef } from './CityLayout';
import { PhysicsWorld, RAPIER } from '../core/PhysicsWorld';

interface Disposable {
  dispose(): void;
}

interface PropSpec {
  halfExtents: Vec3;
  mass: number;
  friction: number;
  restitution: number;
  linearDamping: number;
  angularDamping: number;
}

interface PropEntry {
  id: string;
  kind: PropKind;
  spawnPos: Vec3;
  spawnYaw: number;
  spec: PropSpec;
  rigidBody: RAPIER.RigidBody;
  collider: RAPIER.Collider;
  mesh: THREE.Group;
  knockedOver: boolean;
  hydrantTriggered: boolean;
  sprayRemaining: number;
  emitAccumulator: number;
  lastShotBurstTime: number;
  jetMesh?: THREE.Mesh;
  splashDiscMesh?: THREE.Mesh;
}

interface WaterParticle {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  age: number;
  maxAge: number;
  groundY: number;
  size: number;
  colorHex: number;
}

interface ImpactParticle {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  age: number;
  maxAge: number;
  size: number;
  colorHex: number;
}

export interface PropRuntimeInfo {
  id: string;
  kind: PropKind;
  position: Vec3;
  knockedOver: boolean;
  hydrantBursting: boolean;
}

const PROP_SPECS: Record<PropKind, PropSpec> = {
  hydrant: {
    halfExtents: { x: 0.21, y: 0.39, z: 0.21 },
    mass: 18,
    friction: 0.45,
    restitution: 0.14,
    linearDamping: 0.2,
    angularDamping: 0.25,
  },
  cone: {
    halfExtents: { x: 0.22, y: 0.36, z: 0.22 },
    mass: 2.6,
    friction: 0.35,
    restitution: 0.24,
    linearDamping: 0.18,
    angularDamping: 0.22,
  },
  crate: {
    halfExtents: { x: 0.42, y: 0.42, z: 0.42 },
    mass: 14,
    friction: 0.5,
    restitution: 0.12,
    linearDamping: 0.22,
    angularDamping: 0.28,
  },
  trash_bin: {
    halfExtents: { x: 0.28, y: 0.44, z: 0.28 },
    mass: 10.5,
    friction: 0.42,
    restitution: 0.18,
    linearDamping: 0.2,
    angularDamping: 0.26,
  },
  barrier: {
    halfExtents: { x: 0.9, y: 0.43, z: 0.23 },
    mass: 15,
    friction: 0.42,
    restitution: 0.16,
    linearDamping: 0.22,
    angularDamping: 0.26,
  },
};

const HYDRANT_SPRAY_DURATION_SEC = 10.0;
const MAX_WATER_PARTICLES = 280;
const MAX_IMPACT_PARTICLES = 96;

/**
 * Spawns and manages interactive Rapier physics props (`hydrant`, `cone`,
 * `crate`, `trash_bin`, `barrier`) from `CityLayout`, handles vehicle/weapon
 * knockovers, and renders animated pressurized water spray fountains when fire
 * hydrants are knocked over or ruptured.
 */
export class PropsManager {
  readonly group: THREE.Group;

  private readonly scene: THREE.Scene;
  private readonly physics: PhysicsWorld;
  private readonly layout: CityLayout;
  private readonly callbacks: SubsystemCallbacks;

  private readonly props: PropEntry[] = [];
  private readonly propsById = new Map<string, PropEntry>();
  private readonly disposables: Disposable[] = [];
  private readonly sharedGeos: Partial<Record<string, THREE.BufferGeometry>> = {};
  private readonly sharedMats: Partial<Record<string, THREE.Material>> = {};

  private waterInst: THREE.InstancedMesh | null = null;
  private readonly waterParticles: WaterParticle[] = [];
  private waterCursor = 0;

  private impactInst: THREE.InstancedMesh | null = null;
  private readonly impactParticles: ImpactParticle[] = [];
  private impactCursor = 0;

  private unsubCollision: (() => void) | null = null;
  private elapsedTime = 0;
  private spawned = false;

  private readonly tmpDummy = new THREE.Object3D();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpVec = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();

  constructor(
    scene: THREE.Scene,
    physics: PhysicsWorld,
    cityLayout: CityLayout,
    callbacks: SubsystemCallbacks = {},
    autoSpawn = true,
  ) {
    this.scene = scene;
    this.physics = physics;
    this.layout = cityLayout;
    this.callbacks = callbacks;

    this.group = new THREE.Group();
    this.group.name = 'CityProps';
    this.scene.add(this.group);

    this.initSharedAssets();
    this.initParticlePools();
    this.unsubCollision = this.physics.onCollision(this.handleCollision);

    if (autoSpawn) {
      this.spawnAll();
    }
  }

  /**
   * Spawns all props defined in `CityLayout.propSpawns` with matching dynamic
   * Rapier rigid bodies and colliders.
   */
  spawnAll(): void {
    if (this.spawned) {
      this.clearProps();
    }

    for (const spawn of this.layout.propSpawns) {
      this.createProp(spawn);
    }

    this.spawned = true;
  }

  /**
   * Syncs awake dynamic prop meshes to Rapier rigid bodies, detects tipped
   * hydrants, and updates water spray & impact particles.
   */
  update(dt: number): void {
    const safeDt = Math.min(Math.max(dt, 0), 0.05);
    this.elapsedTime += safeDt;

    for (const prop of this.props) {
      const rb = prop.rigidBody;
      const t = rb.translation();
      const r = rb.rotation();

      if (!rb.isSleeping()) {
        prop.mesh.position.set(t.x, t.y, t.z);
        prop.mesh.quaternion.set(r.x, r.y, r.z, r.w);
      }

      // Check knockover tilt or horizontal displacement from spawn
      this.tmpQuat.set(r.x, r.y, r.z, r.w);
      this.tmpVec.set(0, 1, 0).applyQuaternion(this.tmpQuat);
      const dx = t.x - prop.spawnPos.x;
      const dz = t.z - prop.spawnPos.z;
      const horizDistSq = dx * dx + dz * dz;

      if (!prop.knockedOver && (this.tmpVec.y < 0.78 || horizDistSq > 0.22)) {
        prop.knockedOver = true;
      }

      if (prop.kind === 'hydrant') {
        if (!prop.hydrantTriggered && prop.knockedOver) {
          this.triggerHydrantBurst(prop);
        }
        this.updateHydrantSpray(prop, safeDt);
      }
    }

    this.updateWaterParticles(safeDt);
    this.updateImpactParticles(safeDt);
  }

  /**
   * Handles bullet/melee hits against props (`WeaponHitEvent`), applying
   * realistic physical knockover impulses and triggering hydrant water bursts.
   */
  handleWeaponHit(hit: WeaponHitEvent): boolean {
    if (hit.targetType !== 'prop') return false;
    const prop = this.propsById.get(hit.targetId);
    if (!prop) return false;

    const rb = prop.rigidBody;
    rb.wakeUp();

    // Prevent shotgun multi-pellet bursts in the exact same shot from launching props too far
    const isSameShotBurst = this.elapsedTime - prop.lastShotBurstTime < 0.04;
    prop.lastShotBurstTime = this.elapsedTime;

    const impulseMag = isSameShotBurst
      ? Math.max(hit.impulse * 0.4, prop.spec.mass * 0.14)
      : Math.max(hit.impulse * 1.15, prop.spec.mass * 0.48);

    const dirLen = Math.hypot(hit.direction.x, hit.direction.y, hit.direction.z) || 1;
    const dx = hit.direction.x / dirLen;
    const dy = hit.direction.y / dirLen;
    const dz = hit.direction.z / dirLen;

    // Apply impulse slightly above center for crisp tipping torque
    const rbPos = rb.translation();
    const hitPoint: Vec3 = {
      x: hit.point.x,
      y: Math.max(hit.point.y, rbPos.y + prop.spec.halfExtents.y * 0.25),
      z: hit.point.z,
    };

    rb.applyImpulseAtPoint(
      {
        x: dx * impulseMag,
        y: (Math.max(0.24, dy + 0.28)) * impulseMag,
        z: dz * impulseMag,
      },
      hitPoint,
      true,
    );

    if (!isSameShotBurst) {
      rb.applyTorqueImpulse(
        {
          x: -dz * prop.spec.mass * 0.22,
          y: (Math.random() - 0.5) * prop.spec.mass * 0.12,
          z: dx * prop.spec.mass * 0.22,
        },
        true,
      );
      this.spawnPropImpactBurst(hit.point, prop.kind);
    }

    if (prop.kind === 'hydrant' && !prop.hydrantTriggered) {
      this.triggerHydrantBurst(prop);
    }

    return true;
  }

  /**
   * Handles nearby explosions (e.g., exploding vehicles), triggering hydrant
   * geysers within the blast radius even before tilt check settles.
   */
  handleExplosion(event: ExplosionEvent): void {
    const rSq = (event.radius * 1.15) ** 2;
    for (const prop of this.props) {
      const t = prop.rigidBody.translation();
      const dx = t.x - event.origin.x;
      const dy = t.y - event.origin.y;
      const dz = t.z - event.origin.z;
      if (dx * dx + dy * dy + dz * dz <= rSq) {
        prop.rigidBody.wakeUp();
        if (prop.kind === 'hydrant' && !prop.hydrantTriggered) {
          this.triggerHydrantBurst(prop);
        }
        this.spawnPropImpactBurst(t, prop.kind);
      }
    }
  }

  /**
   * Applies an explicit world impulse to a prop by ID.
   */
  applyImpulse(propId: string, impulse: Vec3, worldPoint?: Vec3): boolean {
    const prop = this.propsById.get(propId);
    if (!prop) return false;
    prop.rigidBody.wakeUp();
    if (worldPoint) {
      prop.rigidBody.applyImpulseAtPoint(impulse, worldPoint, true);
    } else {
      prop.rigidBody.applyImpulse(impulse, true);
    }
    return true;
  }

  getProp(id: string): PropRuntimeInfo | undefined {
    const prop = this.propsById.get(id);
    if (!prop) return undefined;
    const t = prop.rigidBody.translation();
    return {
      id: prop.id,
      kind: prop.kind,
      position: { x: t.x, y: t.y, z: t.z },
      knockedOver: prop.knockedOver,
      hydrantBursting: prop.sprayRemaining > 0,
    };
  }

  getAllProps(): PropRuntimeInfo[] {
    return this.props.map((prop) => {
      const t = prop.rigidBody.translation();
      return {
        id: prop.id,
        kind: prop.kind,
        position: { x: t.x, y: t.y, z: t.z },
        knockedOver: prop.knockedOver,
        hydrantBursting: prop.sprayRemaining > 0,
      };
    });
  }

  getPropCount(): number {
    return this.props.length;
  }

  getActiveHydrantBurstCount(): number {
    let count = 0;
    for (const prop of this.props) {
      if (prop.sprayRemaining > 0) count++;
    }
    return count;
  }

  /**
   * Restores all dynamic props to their initial sidewalk positions, orientations,
   * and zero velocity, and clears all active water fountains & particle effects.
   */
  reset(): void {
    for (const prop of this.props) {
      const halfY = prop.spec.halfExtents.y;
      const halfYaw = prop.spawnYaw * 0.5;
      const rot: Quat = {
        x: 0,
        y: Math.sin(halfYaw),
        z: 0,
        w: Math.cos(halfYaw),
      };
      const centerPos: Vec3 = {
        x: prop.spawnPos.x,
        y: prop.spawnPos.y + halfY,
        z: prop.spawnPos.z,
      };

      prop.rigidBody.setTranslation(centerPos, true);
      prop.rigidBody.setRotation(rot, true);
      prop.rigidBody.setLinvel({ x: 0, y: 0, z: 0 }, true);
      prop.rigidBody.setAngvel({ x: 0, y: 0, z: 0 }, true);
      prop.rigidBody.sleep();

      prop.mesh.position.set(centerPos.x, centerPos.y, centerPos.z);
      prop.mesh.quaternion.set(rot.x, rot.y, rot.z, rot.w);

      prop.knockedOver = false;
      prop.hydrantTriggered = false;
      prop.sprayRemaining = 0;
      prop.emitAccumulator = 0;
      prop.lastShotBurstTime = -10;

      if (prop.jetMesh) prop.jetMesh.visible = false;
      if (prop.splashDiscMesh) prop.splashDiscMesh.visible = false;
    }

    this.clearParticlePools();
  }

  /**
   * Removes all prop rigid bodies from `PhysicsWorld`, unsubscribes collision
   * listeners, and disposes all geometries, materials, and textures.
   */
  dispose(): void {
    if (this.unsubCollision) {
      this.unsubCollision();
      this.unsubCollision = null;
    }

    this.clearProps();
    this.clearParticlePools();

    if (this.waterInst) {
      this.group.remove(this.waterInst);
      this.waterInst = null;
    }
    if (this.impactInst) {
      this.group.remove(this.impactInst);
      this.impactInst = null;
    }

    this.scene.remove(this.group);

    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
  }

  // ---------------------------------------------------------------------------
  // Prop Creation & Stylized Meshes
  // ---------------------------------------------------------------------------

  private createProp(spawn: PropSpawnDef): void {
    const spec = PROP_SPECS[spawn.kind];
    const centerPos: Vec3 = {
      x: spawn.position.x,
      y: spawn.position.y + spec.halfExtents.y,
      z: spawn.position.z,
    };

    const { rigidBody, collider } = this.physics.createDynamicBox(centerPos, spec.halfExtents, {
      mass: spec.mass,
      friction: spec.friction,
      restitution: spec.restitution,
      linearDamping: spec.linearDamping,
      angularDamping: spec.angularDamping,
      collisionGroups: CollisionGroups.PROP,
      rotationY: spawn.yaw,
      entityType: 'prop',
      entityId: spawn.id,
      subType: spawn.kind,
      activeEvents: RAPIER.ActiveEvents.COLLISION_EVENTS,
    });

    const mesh = this.buildPropMesh(spawn.kind);
    mesh.position.set(centerPos.x, centerPos.y, centerPos.z);
    mesh.rotation.y = spawn.yaw;
    this.group.add(mesh);

    const entry: PropEntry = {
      id: spawn.id,
      kind: spawn.kind,
      spawnPos: { ...spawn.position },
      spawnYaw: spawn.yaw,
      spec,
      rigidBody,
      collider,
      mesh,
      knockedOver: false,
      hydrantTriggered: false,
      sprayRemaining: 0,
      emitAccumulator: 0,
      lastShotBurstTime: -10,
    };

    // Add sidewalk pipe flange stub & hidden geyser jet column for hydrants
    if (spawn.kind === 'hydrant') {
      const flangeMesh = new THREE.Mesh(
        this.sharedGeos.hydrantStub!,
        this.sharedMats.darkMetal!,
      );
      flangeMesh.position.set(spawn.position.x, spawn.position.y + 0.025, spawn.position.z);
      flangeMesh.receiveShadow = true;
      this.group.add(flangeMesh);

      const jetMesh = new THREE.Mesh(this.sharedGeos.jetColumn!, this.sharedMats.hydrantJet!);
      jetMesh.position.set(spawn.position.x, spawn.position.y + 1.85, spawn.position.z);
      jetMesh.visible = false;
      this.group.add(jetMesh);

      const splashMesh = new THREE.Mesh(this.sharedGeos.splashDisc!, this.sharedMats.hydrantSplash!);
      splashMesh.position.set(spawn.position.x, spawn.position.y + 0.025, spawn.position.z);
      splashMesh.visible = false;
      this.group.add(splashMesh);

      entry.jetMesh = jetMesh;
      entry.splashDiscMesh = splashMesh;
    }

    this.props.push(entry);
    this.propsById.set(entry.id, entry);
  }

  private buildPropMesh(kind: PropKind): THREE.Group {
    const root = new THREE.Group();

    switch (kind) {
      case 'hydrant': {
        // Centered at y=0, total height 0.78m (-0.39 to +0.39)
        const base = new THREE.Mesh(this.sharedGeos.hydrantBase!, this.sharedMats.darkMetal!);
        base.position.y = -0.35;
        base.castShadow = true;
        base.receiveShadow = true;
        root.add(base);

        const body = new THREE.Mesh(this.sharedGeos.hydrantBody!, this.sharedMats.hydrantRed!);
        body.position.y = -0.02;
        body.castShadow = true;
        body.receiveShadow = true;
        root.add(body);

        const collar = new THREE.Mesh(this.sharedGeos.hydrantCollar!, this.sharedMats.hydrantRed!);
        collar.position.y = 0.2;
        collar.castShadow = true;
        root.add(collar);

        const dome = new THREE.Mesh(this.sharedGeos.hydrantDome!, this.sharedMats.hydrantRed!);
        dome.position.y = 0.28;
        dome.castShadow = true;
        root.add(dome);

        const nut = new THREE.Mesh(this.sharedGeos.hydrantNut!, this.sharedMats.silverMetal!);
        nut.position.y = 0.36;
        root.add(nut);

        const nozzleX = new THREE.Mesh(this.sharedGeos.hydrantNozzle!, this.sharedMats.silverMetal!);
        nozzleX.position.y = 0.08;
        nozzleX.castShadow = true;
        root.add(nozzleX);
        break;
      }

      case 'cone': {
        // Centered at y=0, total height 0.72m (-0.36 to +0.36)
        const base = new THREE.Mesh(this.sharedGeos.coneBase!, this.sharedMats.darkRubber!);
        base.position.y = -0.335;
        base.castShadow = true;
        base.receiveShadow = true;
        root.add(base);

        const body = new THREE.Mesh(this.sharedGeos.coneBody!, this.sharedMats.coneOrange!);
        body.position.y = 0.02;
        body.castShadow = true;
        body.receiveShadow = true;
        root.add(body);

        const stripe = new THREE.Mesh(this.sharedGeos.coneStripe!, this.sharedMats.whiteReflective!);
        stripe.position.y = 0.06;
        root.add(stripe);
        break;
      }

      case 'crate': {
        // Centered at y=0, 0.84m cube (-0.42 to +0.42)
        const core = new THREE.Mesh(this.sharedGeos.crateCore!, this.sharedMats.crateWood!);
        core.castShadow = true;
        core.receiveShadow = true;
        root.add(core);

        const topFrame = new THREE.Mesh(this.sharedGeos.crateTrim!, this.sharedMats.crateDarkWood!);
        topFrame.position.y = 0.35;
        topFrame.castShadow = true;
        root.add(topFrame);

        const botFrame = new THREE.Mesh(this.sharedGeos.crateTrim!, this.sharedMats.crateDarkWood!);
        botFrame.position.y = -0.35;
        botFrame.castShadow = true;
        root.add(botFrame);

        const brace = new THREE.Mesh(this.sharedGeos.crateBrace!, this.sharedMats.crateDarkWood!);
        brace.rotation.z = Math.PI * 0.25;
        root.add(brace);
        break;
      }

      case 'trash_bin': {
        // Centered at y=0, total height 0.88m (-0.44 to +0.44)
        const body = new THREE.Mesh(this.sharedGeos.binBody!, this.sharedMats.binGreen!);
        body.position.y = -0.06;
        body.castShadow = true;
        body.receiveShadow = true;
        root.add(body);

        const rim = new THREE.Mesh(this.sharedGeos.binRim!, this.sharedMats.silverMetal!);
        rim.position.y = 0.31;
        rim.castShadow = true;
        root.add(rim);

        const dome = new THREE.Mesh(this.sharedGeos.binDome!, this.sharedMats.silverMetal!);
        dome.position.y = 0.34;
        dome.castShadow = true;
        root.add(dome);
        break;
      }

      case 'barrier': {
        // Centered at y=0, 1.80m x 0.86m x 0.46m (-0.43 to +0.43)
        const plank = new THREE.Mesh(this.sharedGeos.barrierPlank!, this.sharedMats.barrierHazard!);
        plank.position.y = 0.22;
        plank.castShadow = true;
        plank.receiveShadow = true;
        root.add(plank);

        const lowerPlank = new THREE.Mesh(this.sharedGeos.barrierLower!, this.sharedMats.coneOrange!);
        lowerPlank.position.y = -0.1;
        lowerPlank.castShadow = true;
        root.add(lowerPlank);

        for (const sx of [-0.68, 0.68]) {
          const leg = new THREE.Mesh(this.sharedGeos.barrierLeg!, this.sharedMats.darkMetal!);
          leg.position.set(sx, -0.02, 0);
          leg.castShadow = true;
          leg.receiveShadow = true;
          root.add(leg);
        }
        break;
      }
    }

    return root;
  }

  // ---------------------------------------------------------------------------
  // Collision Handling & Hydrant Water Spray
  // ---------------------------------------------------------------------------

  private readonly handleCollision = (
    h1: number,
    h2: number,
    started: boolean,
    meta1: { entityType: string; entityId: string } | undefined,
    meta2: { entityType: string; entityId: string } | undefined,
  ): void => {
    if (!started || !meta1 || !meta2) return;

    let propId: string | null = null;
    let otherHandle = -1;
    let otherType = '';

    if (meta1.entityType === 'prop' && (meta2.entityType === 'vehicle' || meta2.entityType === 'player')) {
      propId = meta1.entityId;
      otherHandle = h2;
      otherType = meta2.entityType;
    } else if (
      meta2.entityType === 'prop' &&
      (meta1.entityType === 'vehicle' || meta1.entityType === 'player')
    ) {
      propId = meta2.entityId;
      otherHandle = h1;
      otherType = meta1.entityType;
    }

    if (!propId) return;
    const prop = this.propsById.get(propId);
    if (!prop) return;

    const otherCollider = this.physics.world.getCollider(otherHandle);
    const otherBody = otherCollider?.parent();
    if (!otherBody) return;

    const vel = otherBody.linvel();
    const horizSpeed = Math.hypot(vel.x, vel.z);

    if (otherType === 'vehicle' && horizSpeed > 2.0) {
      prop.rigidBody.wakeUp();
      const dirX = vel.x / horizSpeed;
      const dirZ = vel.z / horizSpeed;
      const launchScale = Math.min(18, horizSpeed * 0.72) * prop.spec.mass;

      prop.rigidBody.applyImpulse(
        {
          x: dirX * launchScale * 0.55,
          y: Math.min(8.5, horizSpeed * 0.36) * prop.spec.mass,
          z: dirZ * launchScale * 0.55,
        },
        true,
      );
      prop.rigidBody.applyTorqueImpulse(
        {
          x: -dirZ * prop.spec.mass * 0.45,
          y: (Math.random() - 0.5) * prop.spec.mass * 0.3,
          z: dirX * prop.spec.mass * 0.45,
        },
        true,
      );

      prop.knockedOver = true;
      const pos = prop.rigidBody.translation();
      this.spawnPropImpactBurst(pos, prop.kind);

      if (prop.kind === 'hydrant' && !prop.hydrantTriggered) {
        this.triggerHydrantBurst(prop);
      }
    }
  };

  private triggerHydrantBurst(prop: PropEntry): void {
    prop.hydrantTriggered = true;
    prop.sprayRemaining = HYDRANT_SPRAY_DURATION_SEC;
    prop.emitAccumulator = 0;

    if (prop.jetMesh) prop.jetMesh.visible = true;
    if (prop.splashDiscMesh) prop.splashDiscMesh.visible = true;

    // Immediate burst of initial droplets
    for (let i = 0; i < 16; i++) {
      this.emitWaterDroplet(prop.spawnPos, 1.0);
    }

    this.callbacks.onBanner?.({
      text: '消防栓破裂噴水！',
      tone: 'info',
      duration: 2.0,
    });
  }

  private updateHydrantSpray(prop: PropEntry, dt: number): void {
    if (prop.sprayRemaining <= 0) {
      if (prop.jetMesh && prop.jetMesh.visible) prop.jetMesh.visible = false;
      if (prop.splashDiscMesh && prop.splashDiscMesh.visible) prop.splashDiscMesh.visible = false;
      return;
    }

    prop.sprayRemaining = Math.max(0, prop.sprayRemaining - dt);
    const pressure = Math.min(1, prop.sprayRemaining / 2.2);

    // Animate vertical water jet column at broken sidewalk flange
    if (prop.jetMesh) {
      const jitter = 0.88 + 0.16 * Math.sin(this.elapsedTime * 34 + prop.spawnPos.x);
      const heightScale = Math.max(0.08, pressure * jitter);
      prop.jetMesh.scale.set(0.85 + 0.25 * pressure, heightScale, 0.85 + 0.25 * pressure);
      prop.jetMesh.position.y = prop.spawnPos.y + 1.85 * heightScale;
    }

    if (prop.splashDiscMesh) {
      const pulse = 1.0 + 0.2 * Math.sin(this.elapsedTime * 18 + prop.spawnPos.z);
      prop.splashDiscMesh.scale.setScalar(pressure * pulse);
    }

    // Emit water droplets
    prop.emitAccumulator += dt * (58 * pressure);
    while (prop.emitAccumulator >= 1) {
      prop.emitAccumulator -= 1;
      this.emitWaterDroplet(prop.spawnPos, pressure);
    }
  }

  private emitWaterDroplet(origin: Vec3, pressure: number): void {
    const p = this.waterParticles[this.waterCursor];
    this.waterCursor = (this.waterCursor + 1) % MAX_WATER_PARTICLES;

    const angle = Math.random() * Math.PI * 2;
    const spread = 0.4 + Math.random() * 1.45;
    p.active = true;
    p.x = origin.x + (Math.random() - 0.5) * 0.12;
    p.y = origin.y + 0.16;
    p.z = origin.z + (Math.random() - 0.5) * 0.12;
    p.vx = Math.cos(angle) * spread;
    p.vy = (7.4 + Math.random() * 4.6) * (0.45 + 0.55 * pressure);
    p.vz = Math.sin(angle) * spread;
    p.age = 0;
    p.maxAge = 0.85 + Math.random() * 0.55;
    p.groundY = origin.y + 0.04;
    p.size = 0.08 + Math.random() * 0.09;
    p.colorHex = Math.random() > 0.35 ? 0xbae6fd : 0xf0f9ff;
  }

  private updateWaterParticles(dt: number): void {
    if (!this.waterInst) return;

    let anyUpdated = false;
    for (let i = 0; i < MAX_WATER_PARTICLES; i++) {
      const p = this.waterParticles[i];
      if (!p.active) continue;

      anyUpdated = true;
      p.age += dt;
      if (p.age >= p.maxAge) {
        p.active = false;
        this.tmpDummy.position.set(0, -100, 0);
        this.tmpDummy.scale.setScalar(0.0001);
        this.tmpDummy.updateMatrix();
        this.waterInst.setMatrixAt(i, this.tmpDummy.matrix);
        continue;
      }

      p.vy -= 14.5 * dt;
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;

      if (p.y < p.groundY && p.vy < 0) {
        p.y = p.groundY;
        p.vy = -p.vy * 0.24;
        p.vx *= 1.35;
        p.vz *= 1.35;
      }

      const lifeT = p.age / p.maxAge;
      const scale = p.size * (1 - lifeT * 0.65);

      this.tmpDummy.position.set(p.x, p.y, p.z);
      this.tmpDummy.rotation.set(0, 0, 0);
      this.tmpDummy.scale.setScalar(scale);
      this.tmpDummy.updateMatrix();
      this.waterInst.setMatrixAt(i, this.tmpDummy.matrix);

      this.tmpColor.setHex(p.colorHex);
      this.waterInst.setColorAt(i, this.tmpColor);
    }

    if (anyUpdated) {
      this.waterInst.instanceMatrix.needsUpdate = true;
      if (this.waterInst.instanceColor) {
        this.waterInst.instanceColor.needsUpdate = true;
      }
    }
  }

  private spawnPropImpactBurst(point: Vec3, kind: PropKind): void {
    const colorHex =
      kind === 'crate'
        ? 0xb4783c
        : kind === 'cone'
          ? 0xf97316
          : kind === 'barrier'
            ? 0xfacc15
            : kind === 'hydrant'
              ? 0x7dd3fc
              : 0x94a3b8;

    const count = 8;
    for (let i = 0; i < count; i++) {
      const p = this.impactParticles[this.impactCursor];
      this.impactCursor = (this.impactCursor + 1) % MAX_IMPACT_PARTICLES;

      const angle = Math.random() * Math.PI * 2;
      const spd = 1.5 + Math.random() * 3.5;
      p.active = true;
      p.x = point.x;
      p.y = point.y + 0.1;
      p.z = point.z;
      p.vx = Math.cos(angle) * spd;
      p.vy = 2.0 + Math.random() * 3.2;
      p.vz = Math.sin(angle) * spd;
      p.age = 0;
      p.maxAge = 0.35 + Math.random() * 0.25;
      p.size = 0.055 + Math.random() * 0.045;
      p.colorHex = colorHex;
    }
  }

  private updateImpactParticles(dt: number): void {
    if (!this.impactInst) return;

    let anyUpdated = false;
    for (let i = 0; i < MAX_IMPACT_PARTICLES; i++) {
      const p = this.impactParticles[i];
      if (!p.active) continue;

      anyUpdated = true;
      p.age += dt;
      if (p.age >= p.maxAge) {
        p.active = false;
        this.tmpDummy.position.set(0, -100, 0);
        this.tmpDummy.scale.setScalar(0.0001);
        this.tmpDummy.updateMatrix();
        this.impactInst.setMatrixAt(i, this.tmpDummy.matrix);
        continue;
      }

      p.vy -= 12.0 * dt;
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;

      const scale = p.size * (1 - p.age / p.maxAge);
      this.tmpDummy.position.set(p.x, p.y, p.z);
      this.tmpDummy.rotation.set(p.age * 8, p.age * 6, 0);
      this.tmpDummy.scale.setScalar(scale);
      this.tmpDummy.updateMatrix();
      this.impactInst.setMatrixAt(i, this.tmpDummy.matrix);

      this.tmpColor.setHex(p.colorHex);
      this.impactInst.setColorAt(i, this.tmpColor);
    }

    if (anyUpdated) {
      this.impactInst.instanceMatrix.needsUpdate = true;
      if (this.impactInst.instanceColor) {
        this.impactInst.instanceColor.needsUpdate = true;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Shared Geometries, Materials & Particle Pools
  // ---------------------------------------------------------------------------

  private initSharedAssets(): void {
    const hazardTex = this.createHazardStripeTexture();

    const registerGeo = (key: string, geo: THREE.BufferGeometry) => {
      this.sharedGeos[key] = geo;
      this.disposables.push(geo);
    };
    const registerMat = (key: string, mat: THREE.Material) => {
      this.sharedMats[key] = mat;
      this.disposables.push(mat);
    };

    registerMat(
      'hydrantRed',
      new THREE.MeshStandardMaterial({ color: '#dc2626', roughness: 0.38, metalness: 0.25 }),
    );
    registerMat(
      'darkMetal',
      new THREE.MeshStandardMaterial({ color: '#1e293b', roughness: 0.55, metalness: 0.6 }),
    );
    registerMat(
      'silverMetal',
      new THREE.MeshStandardMaterial({ color: '#cbd5e1', roughness: 0.32, metalness: 0.72 }),
    );
    registerMat(
      'coneOrange',
      new THREE.MeshStandardMaterial({ color: '#f97316', roughness: 0.52, metalness: 0.08 }),
    );
    registerMat(
      'darkRubber',
      new THREE.MeshStandardMaterial({ color: '#1f2937', roughness: 0.85, metalness: 0.05 }),
    );
    registerMat(
      'whiteReflective',
      new THREE.MeshStandardMaterial({
        color: '#f8fafc',
        emissive: '#e2e8f0',
        emissiveIntensity: 0.18,
        roughness: 0.3,
      }),
    );
    registerMat(
      'crateWood',
      new THREE.MeshStandardMaterial({ color: '#b7793c', roughness: 0.85, metalness: 0.02 }),
    );
    registerMat(
      'crateDarkWood',
      new THREE.MeshStandardMaterial({ color: '#7c4a21', roughness: 0.88, metalness: 0.02 }),
    );
    registerMat(
      'binGreen',
      new THREE.MeshStandardMaterial({ color: '#2b5e4e', roughness: 0.55, metalness: 0.28 }),
    );
    registerMat(
      'barrierHazard',
      new THREE.MeshStandardMaterial({ map: hazardTex, roughness: 0.52, metalness: 0.12 }),
    );
    registerMat(
      'hydrantJet',
      new THREE.MeshBasicMaterial({
        color: '#bae6fd',
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
      }),
    );
    registerMat(
      'hydrantSplash',
      new THREE.MeshBasicMaterial({
        color: '#e0f2fe',
        transparent: true,
        opacity: 0.48,
        depthWrite: false,
      }),
    );
    this.disposables.push(hazardTex);

    // Hydrant parts (centered height 0.78 -> [-0.39..+0.39])
    registerGeo('hydrantBase', new THREE.CylinderGeometry(0.19, 0.21, 0.08, 10));
    registerGeo('hydrantBody', new THREE.CylinderGeometry(0.145, 0.155, 0.58, 10));
    registerGeo('hydrantCollar', new THREE.CylinderGeometry(0.175, 0.175, 0.06, 10));
    registerGeo('hydrantDome', new THREE.SphereGeometry(0.145, 10, 8, 0, Math.PI * 2, 0, Math.PI * 0.5));
    registerGeo('hydrantNut', new THREE.CylinderGeometry(0.045, 0.045, 0.07, 6));
    const nozzleGeo = new THREE.CylinderGeometry(0.055, 0.055, 0.4, 8);
    nozzleGeo.rotateZ(Math.PI / 2);
    registerGeo('hydrantNozzle', nozzleGeo);
    registerGeo('hydrantStub', new THREE.CylinderGeometry(0.18, 0.2, 0.05, 10));
    registerGeo('jetColumn', new THREE.CylinderGeometry(0.16, 0.07, 3.6, 10, 1, true));
    const splashGeo = new THREE.CircleGeometry(1.15, 18);
    splashGeo.rotateX(-Math.PI / 2);
    registerGeo('splashDisc', splashGeo);

    // Cone parts (centered height 0.72 -> [-0.36..+0.36])
    registerGeo('coneBase', new THREE.BoxGeometry(0.44, 0.05, 0.44));
    registerGeo('coneBody', new THREE.CylinderGeometry(0.045, 0.175, 0.67, 12));
    registerGeo('coneStripe', new THREE.CylinderGeometry(0.092, 0.125, 0.17, 12));

    // Crate parts (0.84m cube)
    registerGeo('crateCore', new THREE.BoxGeometry(0.78, 0.78, 0.78));
    registerGeo('crateTrim', new THREE.BoxGeometry(0.84, 0.14, 0.84));
    registerGeo('crateBrace', new THREE.BoxGeometry(0.9, 0.1, 0.82));

    // Trash bin parts (centered height 0.88 -> [-0.44..+0.44])
    registerGeo('binBody', new THREE.CylinderGeometry(0.26, 0.23, 0.74, 12));
    registerGeo('binRim', new THREE.CylinderGeometry(0.28, 0.28, 0.06, 12));
    registerGeo('binDome', new THREE.SphereGeometry(0.25, 12, 8, 0, Math.PI * 2, 0, Math.PI * 0.48));

    // Barrier parts (1.80 x 0.86 x 0.46)
    registerGeo('barrierPlank', new THREE.BoxGeometry(1.8, 0.28, 0.12));
    registerGeo('barrierLower', new THREE.BoxGeometry(1.72, 0.14, 0.08));
    registerGeo('barrierLeg', new THREE.BoxGeometry(0.1, 0.82, 0.46));
  }

  private initParticlePools(): void {
    // Water droplets pool
    const wGeo = new THREE.SphereGeometry(1, 6, 5);
    const wMat = new THREE.MeshBasicMaterial({
      color: '#ffffff',
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
    });
    const wInst = new THREE.InstancedMesh(wGeo, wMat, MAX_WATER_PARTICLES);
    wInst.frustumCulled = false;

    for (let i = 0; i < MAX_WATER_PARTICLES; i++) {
      this.waterParticles.push({
        active: false,
        x: 0,
        y: -100,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        age: 0,
        maxAge: 1,
        groundY: 0.18,
        size: 0.1,
        colorHex: 0xbae6fd,
      });
      this.tmpDummy.position.set(0, -100, 0);
      this.tmpDummy.scale.setScalar(0.0001);
      this.tmpDummy.updateMatrix();
      wInst.setMatrixAt(i, this.tmpDummy.matrix);
      this.tmpColor.setHex(0xbae6fd);
      wInst.setColorAt(i, this.tmpColor);
    }
    wInst.instanceMatrix.needsUpdate = true;
    if (wInst.instanceColor) wInst.instanceColor.needsUpdate = true;
    this.group.add(wInst);
    this.waterInst = wInst;
    this.disposables.push(wGeo, wMat);

    // Impact debris pool
    const iGeo = new THREE.BoxGeometry(1, 1, 1);
    const iMat = new THREE.MeshBasicMaterial({ color: '#ffffff' });
    const iInst = new THREE.InstancedMesh(iGeo, iMat, MAX_IMPACT_PARTICLES);
    iInst.frustumCulled = false;

    for (let i = 0; i < MAX_IMPACT_PARTICLES; i++) {
      this.impactParticles.push({
        active: false,
        x: 0,
        y: -100,
        z: 0,
        vx: 0,
        vy: 0,
        vz: 0,
        age: 0,
        maxAge: 0.5,
        size: 0.06,
        colorHex: 0xfacc15,
      });
      this.tmpDummy.position.set(0, -100, 0);
      this.tmpDummy.scale.setScalar(0.0001);
      this.tmpDummy.updateMatrix();
      iInst.setMatrixAt(i, this.tmpDummy.matrix);
      this.tmpColor.setHex(0xfacc15);
      iInst.setColorAt(i, this.tmpColor);
    }
    iInst.instanceMatrix.needsUpdate = true;
    if (iInst.instanceColor) iInst.instanceColor.needsUpdate = true;
    this.group.add(iInst);
    this.impactInst = iInst;
    this.disposables.push(iGeo, iMat);
  }

  private clearParticlePools(): void {
    if (this.waterInst) {
      for (let i = 0; i < MAX_WATER_PARTICLES; i++) {
        this.waterParticles[i].active = false;
        this.tmpDummy.position.set(0, -100, 0);
        this.tmpDummy.scale.setScalar(0.0001);
        this.tmpDummy.updateMatrix();
        this.waterInst.setMatrixAt(i, this.tmpDummy.matrix);
      }
      this.waterInst.instanceMatrix.needsUpdate = true;
    }

    if (this.impactInst) {
      for (let i = 0; i < MAX_IMPACT_PARTICLES; i++) {
        this.impactParticles[i].active = false;
        this.tmpDummy.position.set(0, -100, 0);
        this.tmpDummy.scale.setScalar(0.0001);
        this.tmpDummy.updateMatrix();
        this.impactInst.setMatrixAt(i, this.tmpDummy.matrix);
      }
      this.impactInst.instanceMatrix.needsUpdate = true;
    }
  }

  private createHazardStripeTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext('2d')!;

    ctx.fillStyle = '#f59e0b';
    ctx.fillRect(0, 0, 256, 64);

    ctx.fillStyle = '#18181b';
    for (let x = -64; x < 320; x += 48) {
      ctx.beginPath();
      ctx.moveTo(x, 64);
      ctx.lineTo(x + 24, 64);
      ctx.lineTo(x + 56, 0);
      ctx.lineTo(x + 32, 0);
      ctx.closePath();
      ctx.fill();
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    return tex;
  }

  private clearProps(): void {
    for (const prop of this.props) {
      this.physics.removeRigidBody(prop.rigidBody);
      this.group.remove(prop.mesh);
      if (prop.jetMesh) this.group.remove(prop.jetMesh);
      if (prop.splashDiscMesh) this.group.remove(prop.splashDiscMesh);
    }

    // Remove remaining non-pool meshes (e.g. hydrant sidewalk flange stubs)
    for (let i = this.group.children.length - 1; i >= 0; i--) {
      const child = this.group.children[i];
      if (child !== this.waterInst && child !== this.impactInst) {
        this.group.remove(child);
      }
    }

    this.props.length = 0;
    this.propsById.clear();
    this.spawned = false;
  }
}
