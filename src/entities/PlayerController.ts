import * as THREE from 'three';
import {
  CollisionGroup,
  CollisionGroups,
  makeCollisionGroups,
  SubsystemCallbacks,
  Vec3,
  VehicleControlInput,
  VehicleInfo,
  WeaponId,
} from '../types';
import { PhysicsWorld, RAPIER } from '../core/PhysicsWorld';
import { CityLayout } from '../world/CityLayout';

export interface PlayerMoveInput {
  forward: number; // -1..+1
  right: number;   // -1..+1
  sprint: boolean;
  jump: boolean;
  handbrake?: boolean;
  hornOrSiren?: boolean;
}

export interface PlayerUpdateOptions {
  isAiming?: boolean;
  aimPitch?: number;
  input?: Partial<PlayerMoveInput>;
}

export interface PlayerControllerOptions {
  scene: THREE.Scene;
  physics: PhysicsWorld;
  layout: CityLayout;
  callbacks?: SubsystemCallbacks;
  maxHealth?: number;
  maxArmor?: number;
  initialArmor?: number;
  attachKeyboard?: boolean;
}

const CAPSULE_RADIUS = 0.30;
const CAPSULE_HALF_HEIGHT = 0.55;
const CAPSULE_CENTER_OFFSET = CAPSULE_RADIUS + CAPSULE_HALF_HEIGHT; // 0.85m

const WALK_SPEED = 5.4;
const SPRINT_SPEED = 9.2;
const AIM_SPEED = 3.2;
const JUMP_VELOCITY = 7.4;
const PLAYER_GRAVITY = 20.0;
const GROUND_ACCEL = 38.0;
const GROUND_DECEL = 30.0;
const AIR_ACCEL = 14.0;
const TURN_SPEED_FREE = 14.0;
const TURN_SPEED_AIM = 22.0;

function normalizeAngle(angle: number): number {
  let a = angle;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

function moveAngleTowards(current: number, target: number, maxStep: number): number {
  const diff = normalizeAngle(target - current);
  if (Math.abs(diff) <= maxStep) return target;
  return normalizeAngle(current + Math.sign(diff) * maxStep);
}

interface CharacterRig {
  root: THREE.Group;
  visualRoot: THREE.Group;
  pelvis: THREE.Group;
  torso: THREE.Group;
  head: THREE.Group;
  leftShoulder: THREE.Group;
  rightShoulder: THREE.Group;
  leftHip: THREE.Group;
  rightHip: THREE.Group;
  weaponMount: THREE.Group;
  weaponModels: Record<WeaponId, THREE.Object3D>;
  muzzleAnchors: Record<WeaponId, THREE.Object3D>;
  leftFistGlove: THREE.Object3D;
  bodyMaterials: THREE.MeshStandardMaterial[];
  baseColors: THREE.Color[];
}

export class PlayerController {
  readonly mesh: THREE.Group;
  readonly rigidBody: RAPIER.RigidBody;
  readonly collider: RAPIER.Collider;
  readonly characterController: RAPIER.KinematicCharacterController;

  private readonly scene: THREE.Scene;
  private readonly physics: PhysicsWorld;
  private readonly layout: CityLayout;
  private readonly callbacks?: SubsystemCallbacks;
  private readonly rig: CharacterRig;
  private readonly shapeForOverlap = new RAPIER.Capsule(CAPSULE_HALF_HEIGHT, CAPSULE_RADIUS);

  private readonly maxHealth: number;
  private readonly maxArmor: number;
  private readonly initialArmor: number;
  private health: number;
  private armor: number;
  private dead = false;

  private readonly position = new THREE.Vector3();
  private readonly velocity = new THREE.Vector3();
  private readonly knockbackVel = new THREE.Vector3();
  private yaw: number;
  private grounded = true;
  private wasGrounded = true;
  private coyoteTimer = 0;
  private jumpBufferTimer = 0;
  private jumpPressedLastFrame = false;

  private inVehicle = false;
  private currentVehicleId: string | null = null;
  private currentVehicleInfo: VehicleInfo | null = null;

  private activeWeapon: WeaponId = 'fists';
  private isAiming = false;
  private aimPitch = 0;

  // Procedural animation state
  private stridePhase = 0;
  private idleTime = 0;
  private punchTimer = 0;
  private punchDuration = 0.24;
  private punchSide: 1 | -1 = 1;
  private firePoseTimer = 0;
  private recoilKick = 0;
  private reloadTimer = 0;
  private reloadDuration = 0;
  private landingSquash = 0;
  private hitFlashTimer = 0;
  private deathBlend = 0;

  // Keyboard tracking
  private readonly keysDown = new Set<string>();
  private inputEnabled = true;
  private keyboardAttached = false;
  private readonly disposables: Array<{ dispose: () => void }> = [];

  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpVecC = new THREE.Vector3();

  constructor(options: PlayerControllerOptions) {
    this.scene = options.scene;
    this.physics = options.physics;
    this.layout = options.layout;
    this.callbacks = options.callbacks;

    this.maxHealth = options.maxHealth ?? 100;
    this.maxArmor = options.maxArmor ?? 100;
    this.initialArmor = options.initialArmor ?? 50;
    this.health = this.maxHealth;
    this.armor = this.initialArmor;

    const spawn = this.layout.playerSpawn;
    this.position.set(spawn.position.x, spawn.position.y, spawn.position.z);
    this.yaw = spawn.yaw;

    // 1. Build Rapier kinematic rigid body + capsule collider + character controller
    const bodyDesc = RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(
      this.position.x,
      this.position.y + CAPSULE_CENTER_OFFSET,
      this.position.z,
    );
    this.rigidBody = this.physics.world.createRigidBody(bodyDesc);

    const colDesc = RAPIER.ColliderDesc.capsule(CAPSULE_HALF_HEIGHT, CAPSULE_RADIUS)
      .setCollisionGroups(CollisionGroups.PLAYER)
      .setActiveEvents(RAPIER.ActiveEvents.COLLISION_EVENTS);
    this.collider = this.physics.world.createCollider(colDesc, this.rigidBody);

    this.physics.registerCollider(this.collider, {
      entityType: 'player',
      entityId: 'player',
      subType: 'protagonist',
    });

    this.characterController = this.physics.world.createCharacterController(0.03);
    this.characterController.setUp({ x: 0, y: 1, z: 0 });
    this.characterController.setMaxSlopeClimbAngle((46 * Math.PI) / 180);
    this.characterController.setMinSlopeSlideAngle((34 * Math.PI) / 180);
    this.characterController.enableAutostep(0.32, 0.18, true);
    this.characterController.enableSnapToGround(0.28);
    this.characterController.setApplyImpulsesToDynamicBodies(true);
    this.characterController.setCharacterMass(75);

    // 2. Build stylized articulated 3D character mesh
    this.rig = this.buildCharacterMesh();
    this.mesh = this.rig.root;
    this.mesh.position.copy(this.position);
    this.mesh.rotation.y = this.yaw;
    this.scene.add(this.mesh);
    this.setActiveWeapon('fists');

    if (options.attachKeyboard ?? true) {
      this.attachKeyboard();
    }
  }

  private createMat(color: number, roughness = 0.65, metalness = 0.08): THREE.MeshStandardMaterial {
    const mat = new THREE.MeshStandardMaterial({ color, roughness, metalness });
    this.disposables.push(mat);
    return mat;
  }

  private createGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.disposables.push(geo);
    return geo;
  }

  private buildCharacterMesh(): CharacterRig {
    const root = new THREE.Group();
    root.name = 'player_root';

    const visualRoot = new THREE.Group();
    root.add(visualRoot);

    const pelvis = new THREE.Group();
    pelvis.position.set(0, 0.78, 0);
    visualRoot.add(pelvis);

    const skinMat = this.createMat(0xe5b894, 0.72, 0.02);
    const jacketMat = this.createMat(0x1b6ca8, 0.58, 0.08);
    const accentMat = this.createMat(0xf59e0b, 0.45, 0.12);
    const shirtMat = this.createMat(0x1e293b, 0.75, 0.04);
    const pantsMat = this.createMat(0x283649, 0.78, 0.05);
    const shoeMat = this.createMat(0xf1f5f9, 0.52, 0.06);
    const hairMat = this.createMat(0x1c1917, 0.85, 0.02);
    const shadesMat = this.createMat(0x090d16, 0.18, 0.65);
    const gloveMat = this.createMat(0x1f2937, 0.6, 0.1);
    const gunDarkMat = this.createMat(0x1e293b, 0.35, 0.72);
    const gunMetalMat = this.createMat(0x94a3b8, 0.25, 0.85);
    const gunWoodMat = this.createMat(0x7c4a2d, 0.65, 0.05);

    const bodyMaterials = [skinMat, jacketMat, accentMat, shirtMat, pantsMat, shoeMat];
    const baseColors = bodyMaterials.map((m) => m.color.clone());

    const makeBox = (
      w: number,
      h: number,
      d: number,
      mat: THREE.Material,
      castShadow = true,
    ): THREE.Mesh => {
      const mesh = new THREE.Mesh(this.createGeo(new THREE.BoxGeometry(w, h, d)), mat);
      mesh.castShadow = castShadow;
      mesh.receiveShadow = true;
      return mesh;
    };

    // Torso (waist at 0, shoulders around +0.52)
    const torso = new THREE.Group();
    torso.position.set(0, 0.04, 0);
    pelvis.add(torso);

    const hipBelt = makeBox(0.42, 0.1, 0.24, shirtMat);
    hipBelt.position.set(0, 0.04, 0);
    torso.add(hipBelt);

    const chest = makeBox(0.46, 0.46, 0.25, jacketMat);
    chest.position.set(0, 0.31, 0);
    torso.add(chest);

    // Front inner shirt V-panel + amber jacket trim so +Z front is visually distinct
    const frontTee = makeBox(0.14, 0.38, 0.03, shirtMat, false);
    frontTee.position.set(0, 0.30, 0.125);
    torso.add(frontTee);

    const collar = makeBox(0.32, 0.08, 0.26, accentMat);
    collar.position.set(0, 0.54, 0);
    torso.add(collar);

    const backStripe = makeBox(0.34, 0.07, 0.03, accentMat, false);
    backStripe.position.set(0, 0.38, -0.125);
    torso.add(backStripe);

    // Head
    const head = new THREE.Group();
    head.position.set(0, 0.58, 0);
    torso.add(head);

    const neck = makeBox(0.13, 0.09, 0.13, skinMat, false);
    neck.position.set(0, 0.03, 0);
    head.add(neck);

    const skull = makeBox(0.28, 0.28, 0.28, skinMat);
    skull.position.set(0, 0.19, 0);
    head.add(skull);

    const hairTop = makeBox(0.30, 0.09, 0.30, hairMat);
    hairTop.position.set(0, 0.34, -0.01);
    head.add(hairTop);

    const hairBack = makeBox(0.29, 0.17, 0.08, hairMat);
    hairBack.position.set(0, 0.23, -0.13);
    head.add(hairBack);

    const shades = makeBox(0.24, 0.065, 0.05, shadesMat, false);
    shades.position.set(0, 0.21, 0.14);
    head.add(shades);

    // Legs (hip pivots at y = 0.78; leg length = 0.78 to reach ground y = 0)
    const buildLeg = (xOffset: number): THREE.Group => {
      const hip = new THREE.Group();
      hip.position.set(xOffset, 0, 0);
      pelvis.add(hip);

      const thigh = makeBox(0.17, 0.64, 0.19, pantsMat);
      thigh.position.set(0, -0.32, 0);
      hip.add(thigh);

      const shoe = makeBox(0.18, 0.14, 0.25, shoeMat);
      shoe.position.set(0, -0.71, 0.03);
      hip.add(shoe);

      return hip;
    };

    const leftHip = buildLeg(0.125);
    const rightHip = buildLeg(-0.125);

    // Arms (local +X is character's left, local -X is character's right)
    const buildArm = (xOffset: number): THREE.Group => {
      const shoulder = new THREE.Group();
      shoulder.position.set(xOffset, 0.48, 0);
      torso.add(shoulder);

      const sleeve = makeBox(0.14, 0.38, 0.15, jacketMat);
      sleeve.position.set(0, -0.19, 0);
      shoulder.add(sleeve);

      const forearm = makeBox(0.12, 0.16, 0.13, skinMat);
      forearm.position.set(0, -0.44, 0);
      shoulder.add(forearm);

      return shoulder;
    };

    const leftShoulder = buildArm(0.31);
    const rightShoulder = buildArm(-0.31);

    const leftFistGlove = makeBox(0.135, 0.11, 0.145, gloveMat);
    leftFistGlove.position.set(0, -0.47, 0);
    leftShoulder.add(leftFistGlove);

    // Weapon mount attached to right hand.
    // Rotating weaponMount.rotation.x = +PI/2 cancels rightShoulder.rotation.x = -PI/2 when aiming,
    // so inside weaponMount +Z points world forward and +Y points world up.
    const weaponMount = new THREE.Group();
    weaponMount.position.set(0, -0.47, 0.02);
    weaponMount.rotation.x = Math.PI / 2;
    rightShoulder.add(weaponMount);

    // Build 4 held weapon models + muzzle anchors
    const fistsGroup = new THREE.Group();
    const rightGlove = makeBox(0.135, 0.145, 0.11, gloveMat);
    fistsGroup.add(rightGlove);
    const fistsMuzzle = new THREE.Object3D();
    fistsMuzzle.position.set(0, 0, 0.18);
    fistsGroup.add(fistsMuzzle);
    weaponMount.add(fistsGroup);

    const pistolGroup = new THREE.Group();
    const pistolGrip = makeBox(0.055, 0.12, 0.075, gunDarkMat);
    pistolGrip.position.set(0, -0.02, 0.02);
    pistolGrip.rotation.x = 0.22;
    pistolGroup.add(pistolGrip);
    const pistolSlide = makeBox(0.055, 0.065, 0.26, gunDarkMat);
    pistolSlide.position.set(0, 0.055, 0.10);
    pistolGroup.add(pistolSlide);
    const pistolTip = makeBox(0.036, 0.036, 0.05, gunMetalMat, false);
    pistolTip.position.set(0, 0.055, 0.24);
    pistolGroup.add(pistolTip);
    const pistolMuzzle = new THREE.Object3D();
    pistolMuzzle.position.set(0, 0.055, 0.28);
    pistolGroup.add(pistolMuzzle);
    weaponMount.add(pistolGroup);

    const smgGroup = new THREE.Group();
    const smgBody = makeBox(0.07, 0.095, 0.36, gunDarkMat);
    smgBody.position.set(0, 0.055, 0.12);
    smgGroup.add(smgBody);
    const smgGrip = makeBox(0.055, 0.11, 0.07, gunDarkMat);
    smgGrip.position.set(0, -0.02, 0.02);
    smgGrip.rotation.x = 0.2;
    smgGroup.add(smgGrip);
    const smgMag = makeBox(0.045, 0.16, 0.065, gunMetalMat);
    smgMag.position.set(0, -0.05, 0.18);
    smgMag.rotation.x = -0.15;
    smgGroup.add(smgMag);
    const smgBarrel = makeBox(0.04, 0.04, 0.14, gunMetalMat);
    smgBarrel.position.set(0, 0.06, 0.35);
    smgGroup.add(smgBarrel);
    const smgMuzzle = new THREE.Object3D();
    smgMuzzle.position.set(0, 0.06, 0.44);
    smgGroup.add(smgMuzzle);
    weaponMount.add(smgGroup);

    const shotgunGroup = new THREE.Group();
    const sgStock = makeBox(0.065, 0.10, 0.22, gunWoodMat);
    sgStock.position.set(0, 0.025, -0.04);
    shotgunGroup.add(sgStock);
    const sgReceiver = makeBox(0.072, 0.09, 0.20, gunDarkMat);
    sgReceiver.position.set(0, 0.055, 0.12);
    shotgunGroup.add(sgReceiver);
    const sgBarrel = makeBox(0.042, 0.042, 0.44, gunMetalMat);
    sgBarrel.position.set(0, 0.072, 0.40);
    shotgunGroup.add(sgBarrel);
    const sgPump = makeBox(0.068, 0.062, 0.18, gunWoodMat);
    sgPump.position.set(0, 0.028, 0.34);
    shotgunGroup.add(sgPump);
    const sgMuzzle = new THREE.Object3D();
    sgMuzzle.position.set(0, 0.072, 0.64);
    shotgunGroup.add(sgMuzzle);
    weaponMount.add(shotgunGroup);

    return {
      root,
      visualRoot,
      pelvis,
      torso,
      head,
      leftShoulder,
      rightShoulder,
      leftHip,
      rightHip,
      weaponMount,
      weaponModels: {
        fists: fistsGroup,
        pistol: pistolGroup,
        smg: smgGroup,
        shotgun: shotgunGroup,
      },
      muzzleAnchors: {
        fists: fistsMuzzle,
        pistol: pistolMuzzle,
        smg: smgMuzzle,
        shotgun: sgMuzzle,
      },
      leftFistGlove,
      bodyMaterials,
      baseColors,
    };
  }

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    this.keysDown.add(e.code);
  };

  private readonly onKeyUp = (e: KeyboardEvent): void => {
    this.keysDown.delete(e.code);
  };

  private readonly onWindowBlur = (): void => {
    this.keysDown.clear();
  };

  attachKeyboard(): void {
    if (this.keyboardAttached || typeof window === 'undefined') return;
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.onWindowBlur);
    this.keyboardAttached = true;
  }

  private readKeyboardInput(): PlayerMoveInput {
    if (!this.inputEnabled) {
      return { forward: 0, right: 0, sprint: false, jump: false, handbrake: false };
    }
    const f =
      (this.keysDown.has('KeyW') || this.keysDown.has('ArrowUp') ? 1 : 0) -
      (this.keysDown.has('KeyS') || this.keysDown.has('ArrowDown') ? 1 : 0);
    const r =
      (this.keysDown.has('KeyD') || this.keysDown.has('ArrowRight') ? 1 : 0) -
      (this.keysDown.has('KeyA') || this.keysDown.has('ArrowLeft') ? 1 : 0);
    const sprint = this.keysDown.has('ShiftLeft') || this.keysDown.has('ShiftRight');
    const jump = this.keysDown.has('Space');
    const hornOrSiren = this.keysDown.has('KeyH') || this.keysDown.has('KeyG');
    return { forward: f, right: r, sprint, jump, handbrake: jump, hornOrSiren };
  }

  setInputEnabled(enabled: boolean): void {
    this.inputEnabled = enabled;
    if (!enabled) {
      this.keysDown.clear();
    }
  }

  setActiveWeapon(weaponId: WeaponId): void {
    this.activeWeapon = weaponId;
    (Object.keys(this.rig.weaponModels) as WeaponId[]).forEach((id) => {
      this.rig.weaponModels[id].visible = id === weaponId;
    });
    this.rig.leftFistGlove.visible = weaponId === 'fists';
  }

  setAiming(aiming: boolean, aimPitch = this.aimPitch): void {
    this.isAiming = aiming;
    this.aimPitch = aimPitch;
  }

  triggerFireAnimation(weaponId: WeaponId = this.activeWeapon): void {
    if (weaponId === 'fists') {
      this.punchTimer = this.punchDuration;
      this.punchSide = this.punchSide === 1 ? -1 : 1;
      return;
    }
    this.firePoseTimer = 0.45;
    this.recoilKick = Math.min(1.0, this.recoilKick + (weaponId === 'shotgun' ? 0.95 : 0.42));
  }

  triggerReloadAnimation(durationSec: number): void {
    if (durationSec <= 0) return;
    this.reloadDuration = durationSec;
    this.reloadTimer = durationSec;
  }

  getMuzzleWorldPosition(target = new THREE.Vector3()): THREE.Vector3 {
    if (this.inVehicle) {
      return target.set(this.position.x, this.position.y + 1.15, this.position.z);
    }
    this.mesh.updateMatrixWorld(true);
    const anchor = this.rig.muzzleAnchors[this.activeWeapon];
    anchor.getWorldPosition(target);
    return target;
  }

  getEyePosition(target = new THREE.Vector3()): THREE.Vector3 {
    return target.set(this.position.x, this.position.y + 1.52, this.position.z);
  }

  update(dt: number, cameraYaw: number, options: PlayerUpdateOptions = {}): void {
    const safeDt = Math.min(Math.max(dt, 0), 0.05);

    if (options.isAiming !== undefined) {
      this.isAiming = options.isAiming;
    }
    if (options.aimPitch !== undefined) {
      this.aimPitch = options.aimPitch;
    }

    if (this.hitFlashTimer > 0) {
      this.hitFlashTimer = Math.max(0, this.hitFlashTimer - safeDt);
      const flashMix = (this.hitFlashTimer / 0.16) * 0.65;
      for (let i = 0; i < this.rig.bodyMaterials.length; i++) {
        this.rig.bodyMaterials[i].color.copy(this.rig.baseColors[i]).lerp(new THREE.Color(0xff3333), flashMix);
      }
    }

    if (this.dead) {
      this.deathBlend = Math.min(1, this.deathBlend + safeDt * 6.5);
      this.velocity.x *= Math.exp(-10 * safeDt);
      this.velocity.z *= Math.exp(-10 * safeDt);
      this.updateAnimations(safeDt, 0);
      return;
    }

    if (this.inVehicle) {
      // Keep logical player position synchronized with occupied vehicle if available
      if (this.currentVehicleInfo) {
        this.position.set(
          this.currentVehicleInfo.position.x,
          this.currentVehicleInfo.position.y,
          this.currentVehicleInfo.position.z,
        );
        this.yaw = this.currentVehicleInfo.yaw;
      }
      return;
    }

    const kb = this.readKeyboardInput();
    const input: PlayerMoveInput = {
      forward: options.input?.forward ?? kb.forward,
      right: options.input?.right ?? kb.right,
      sprint: options.input?.sprint ?? kb.sprint,
      jump: options.input?.jump ?? kb.jump,
    };

    // Edge-trigger jump + small input buffer + coyote time
    const jumpEdge = input.jump && !this.jumpPressedLastFrame;
    this.jumpPressedLastFrame = input.jump;
    if (jumpEdge) {
      this.jumpBufferTimer = 0.12;
    } else {
      this.jumpBufferTimer = Math.max(0, this.jumpBufferTimer - safeDt);
    }

    if (this.grounded) {
      this.coyoteTimer = 0.12;
    } else {
      this.coyoteTimer = Math.max(0, this.coyoteTimer - safeDt);
    }

    // Compute camera-relative horizontal movement direction
    const camForwardX = Math.sin(cameraYaw);
    const camForwardZ = Math.cos(cameraYaw);
    const camRightX = -Math.cos(cameraYaw);
    const camRightZ = Math.sin(cameraYaw);

    let wishX = camForwardX * input.forward + camRightX * input.right;
    let wishZ = camForwardZ * input.forward + camRightZ * input.right;
    const wishLen = Math.hypot(wishX, wishZ);
    if (wishLen > 1e-4) {
      wishX /= wishLen;
      wishZ /= wishLen;
    } else {
      wishX = 0;
      wishZ = 0;
    }

    const targetSpeed = this.isAiming
      ? AIM_SPEED
      : input.sprint && wishLen > 0.1
        ? SPRINT_SPEED
        : WALK_SPEED;

    const targetVx = wishX * targetSpeed;
    const targetVz = wishZ * targetSpeed;

    const accel = this.grounded ? (wishLen > 0.1 ? GROUND_ACCEL : GROUND_DECEL) : AIR_ACCEL;
    const blend = 1 - Math.exp(-accel * safeDt);
    this.velocity.x += (targetVx - this.velocity.x) * blend;
    this.velocity.z += (targetVz - this.velocity.z) * blend;

    // Knockback impulse decay
    this.knockbackVel.x *= Math.exp(-8.5 * safeDt);
    this.knockbackVel.z *= Math.exp(-8.5 * safeDt);
    if (Math.hypot(this.knockbackVel.x, this.knockbackVel.z) < 0.04) {
      this.knockbackVel.x = 0;
      this.knockbackVel.z = 0;
    }

    // Jump execution
    if (this.jumpBufferTimer > 0 && this.coyoteTimer > 0) {
      this.velocity.y = JUMP_VELOCITY;
      this.grounded = false;
      this.coyoteTimer = 0;
      this.jumpBufferTimer = 0;
    } else if (this.knockbackVel.y > 0.1) {
      this.velocity.y = Math.max(this.velocity.y, this.knockbackVel.y);
      this.knockbackVel.y = 0;
      this.grounded = false;
    }

    // Apply player gravity
    this.velocity.y = Math.max(this.velocity.y - PLAYER_GRAVITY * safeDt, -28);

    // Configure snap-to-ground: disable while ascending so jumps never stick
    if (this.velocity.y > 0.05 || !this.wasGrounded) {
      this.characterController.disableSnapToGround();
    } else {
      this.characterController.enableSnapToGround(0.28);
    }

    const desiredDelta = {
      x: (this.velocity.x + this.knockbackVel.x) * safeDt,
      y: this.velocity.y * safeDt,
      z: (this.velocity.z + this.knockbackVel.z) * safeDt,
    };

    this.characterController.computeColliderMovement(
      this.collider,
      desiredDelta,
      RAPIER.QueryFilterFlags.EXCLUDE_SENSORS,
      CollisionGroups.PLAYER,
    );

    const computed = this.characterController.computedMovement();
    this.wasGrounded = this.grounded;
    this.grounded = this.characterController.computedGrounded();

    if (!this.wasGrounded && this.grounded && this.velocity.y < -4.0) {
      this.landingSquash = Math.min(0.22, Math.abs(this.velocity.y) * 0.015);
    }

    if (this.grounded && this.velocity.y < 0) {
      this.velocity.y = -0.8;
    } else if (!this.grounded && this.velocity.y > 0 && computed.y < desiredDelta.y * 0.25) {
      // Head bumped ceiling
      this.velocity.y = 0;
    }

    const boundLimit = this.layout.playableHalfSize - 0.6;
    const nextX = THREE.MathUtils.clamp(this.position.x + computed.x, -boundLimit, boundLimit);
    let nextY = this.position.y + computed.y;
    const nextZ = THREE.MathUtils.clamp(this.position.z + computed.z, -boundLimit, boundLimit);

    if (nextY < -4) {
      // Safety net against any unexpected world fall-through
      nextY = 1.0;
      this.velocity.y = 0;
    }

    this.position.set(nextX, nextY, nextZ);

    const nextCenter = {
      x: this.position.x,
      y: this.position.y + CAPSULE_CENTER_OFFSET,
      z: this.position.z,
    };
    this.rigidBody.setTranslation(nextCenter, true);
    this.physics.world.propagateModifiedBodyPositionsToColliders();

    // Smooth character yaw rotation
    const horizSpeed = Math.hypot(this.velocity.x, this.velocity.z);
    if (this.isAiming || this.firePoseTimer > 0 || this.punchTimer > 0) {
      this.yaw = moveAngleTowards(this.yaw, cameraYaw, TURN_SPEED_AIM * safeDt);
    } else if (wishLen > 0.1 && horizSpeed > 0.25) {
      const moveYaw = Math.atan2(wishX, wishZ);
      this.yaw = moveAngleTowards(this.yaw, moveYaw, TURN_SPEED_FREE * safeDt);
    }

    this.mesh.position.copy(this.position);
    this.mesh.rotation.y = this.yaw;

    this.updateAnimations(safeDt, horizSpeed);
  }

  private updateAnimations(dt: number, horizSpeed: number): void {
    this.idleTime += dt;
    this.firePoseTimer = Math.max(0, this.firePoseTimer - dt);
    this.recoilKick *= Math.exp(-18 * dt);
    this.landingSquash *= Math.exp(-14 * dt);

    if (this.punchTimer > 0) {
      this.punchTimer = Math.max(0, this.punchTimer - dt);
    }
    if (this.reloadTimer > 0) {
      this.reloadTimer = Math.max(0, this.reloadTimer - dt);
    }

    if (this.dead) {
      this.rig.visualRoot.rotation.x = -this.deathBlend * (Math.PI / 2 - 0.08);
      this.rig.visualRoot.position.y = this.deathBlend * 0.22;
      this.rig.leftShoulder.rotation.set(0.2, 0, 0.35);
      this.rig.rightShoulder.rotation.set(0.2, 0, -0.35);
      return;
    }

    this.rig.visualRoot.rotation.x = 0;
    this.rig.visualRoot.position.y = -this.landingSquash * 0.45;
    this.rig.visualRoot.scale.set(
      1 + this.landingSquash * 0.35,
      1 - this.landingSquash * 0.55,
      1 + this.landingSquash * 0.35,
    );

    const speedFactor = THREE.MathUtils.clamp(horizSpeed / WALK_SPEED, 0, 1.65);
    const moving = this.grounded && horizSpeed > 0.3;

    if (moving) {
      this.stridePhase += dt * (5.2 + horizSpeed * 1.45);
    } else {
      // Smoothly relax stride phase toward neutral stance
      const targetPhase = Math.round(this.stridePhase / Math.PI) * Math.PI;
      this.stridePhase += (targetPhase - this.stridePhase) * (1 - Math.exp(-10 * dt));
    }

    const strideSin = Math.sin(this.stridePhase);
    const legAmp = moving ? THREE.MathUtils.clamp(speedFactor * 0.55, 0.05, 0.78) : 0;
    const armAmp = moving ? THREE.MathUtils.clamp(speedFactor * 0.48, 0.04, 0.65) : 0;
    const bob = moving
      ? Math.abs(Math.cos(this.stridePhase)) * 0.042 * Math.min(speedFactor, 1.4)
      : Math.sin(this.idleTime * 2.4) * 0.012;

    this.rig.pelvis.position.y = 0.78 + bob;

    // Legs
    if (this.grounded) {
      this.rig.leftHip.rotation.x = strideSin * legAmp;
      this.rig.rightHip.rotation.x = -strideSin * legAmp;
    } else {
      // Airborne jump pose
      this.rig.leftHip.rotation.x = THREE.MathUtils.lerp(this.rig.leftHip.rotation.x, -0.42, 12 * dt);
      this.rig.rightHip.rotation.x = THREE.MathUtils.lerp(this.rig.rightHip.rotation.x, 0.32, 12 * dt);
    }

    // Torso lean & punch twist
    let torsoPitch = moving ? Math.max(0, speedFactor - 0.6) * 0.12 : 0;
    let torsoYaw = 0;

    // Upper-body aiming / weapon pose
    const holdingGun = this.activeWeapon !== 'fists';
    const aimActive = this.isAiming || this.firePoseTimer > 0;
    const clampedPitch = THREE.MathUtils.clamp(this.aimPitch, -0.75, 0.65);

    if (this.punchTimer > 0) {
      // Crisp punch animation
      const t = 1 - this.punchTimer / this.punchDuration;
      const thrust = Math.sin(t * Math.PI);
      torsoYaw = -this.punchSide * thrust * 0.52;
      torsoPitch += thrust * 0.18;

      if (this.punchSide === 1) {
        this.rig.rightShoulder.rotation.set(-1.52 * thrust - 0.25, 0.18 * thrust, -0.08);
        this.rig.leftShoulder.rotation.set(-0.35, 0, 0.15);
      } else {
        this.rig.leftShoulder.rotation.set(-1.52 * thrust - 0.25, -0.18 * thrust, 0.08);
        this.rig.rightShoulder.rotation.set(-0.35, 0, -0.15);
      }
    } else if (holdingGun && aimActive) {
      const aimShoulderX = -Math.PI / 2 - clampedPitch - this.recoilKick * 0.35;
      const reloadTilt =
        this.reloadTimer > 0
          ? Math.sin((this.reloadTimer / Math.max(this.reloadDuration, 0.1)) * Math.PI) * 0.45
          : 0;
      this.rig.rightShoulder.rotation.set(aimShoulderX + reloadTilt, 0.06, -0.05);

      if (this.activeWeapon === 'smg' || this.activeWeapon === 'shotgun') {
        // Two-handed support grip
        this.rig.leftShoulder.rotation.set(
          aimShoulderX + 0.12 + reloadTilt * 0.7,
          -0.52,
          0.12,
        );
      } else {
        this.rig.leftShoulder.rotation.set(-0.45 - clampedPitch * 0.35, -0.12, 0.12);
      }
      this.rig.head.rotation.x = -clampedPitch * 0.55;
    } else if (holdingGun) {
      // Relaxed carry pose while walking/idle
      const sway = moving ? -strideSin * armAmp * 0.35 : Math.sin(this.idleTime * 2.1) * 0.03;
      const reloadTilt =
        this.reloadTimer > 0
          ? Math.sin((this.reloadTimer / Math.max(this.reloadDuration, 0.1)) * Math.PI) * 0.5
          : 0;
      this.rig.rightShoulder.rotation.set(-0.42 + sway + reloadTilt, 0.05, -0.08);
      this.rig.leftShoulder.rotation.set(strideSin * armAmp + sway * 0.5, 0, 0.08);
      this.rig.head.rotation.x = 0;
    } else {
      // Unarmed idle / walk / jump
      if (!this.grounded) {
        this.rig.leftShoulder.rotation.set(-0.65, 0, 0.35);
        this.rig.rightShoulder.rotation.set(-0.55, 0, -0.35);
      } else {
        const idleBreath = Math.sin(this.idleTime * 2.4) * 0.035;
        this.rig.leftShoulder.rotation.set(strideSin * armAmp + idleBreath, 0, 0.08);
        this.rig.rightShoulder.rotation.set(-strideSin * armAmp - idleBreath, 0, -0.08);
      }
      this.rig.head.rotation.x = 0;
    }

    this.rig.torso.rotation.x = torsoPitch;
    this.rig.torso.rotation.y = torsoYaw;
  }

  /**
   * Transitions player cleanly into vehicle-driving mode:
   * hides character mesh, disables capsule collider safely so it never interferes with the car,
   * and binds vehicle state.
   */
  enterVehicle(vehicle: VehicleInfo | string): void {
    const vehicleId = typeof vehicle === 'string' ? vehicle : vehicle.id;
    const info = typeof vehicle === 'string' ? null : vehicle;

    this.inVehicle = true;
    this.currentVehicleId = vehicleId;
    this.currentVehicleInfo = info;
    this.isAiming = false;
    this.velocity.set(0, 0, 0);
    this.knockbackVel.set(0, 0, 0);

    this.mesh.visible = false;
    this.collider.setEnabled(false);
    this.rigidBody.setEnabled(false);

    if (info) {
      this.position.set(info.position.x, info.position.y, info.position.z);
      this.yaw = info.yaw;
    }
  }

  /**
   * Updates stored vehicle pose while player is inside a vehicle so player position/heading stay synced.
   */
  syncVehiclePose(vehicle: VehicleInfo): void {
    if (!this.inVehicle) return;
    this.currentVehicleInfo = vehicle;
    this.currentVehicleId = vehicle.id;
    this.position.set(vehicle.position.x, vehicle.position.y, vehicle.position.z);
    this.yaw = vehicle.yaw;
  }

  /**
   * Restores player safely next to the driver door (or nearest unobstructed spot) without clipping into walls.
   */
  exitVehicle(preferredExitPos?: Vec3, vehicle?: VehicleInfo): Vec3 {
    const refVehicle = vehicle ?? this.currentVehicleInfo;
    const vehPos = refVehicle?.position ?? this.position;
    const vehYaw = refVehicle?.yaw ?? this.yaw;

    const fwdX = Math.sin(vehYaw);
    const fwdZ = Math.cos(vehYaw);
    const leftX = Math.cos(vehYaw);
    const leftZ = -Math.sin(vehYaw);

    const candidates: Vec3[] = [];
    if (preferredExitPos) {
      candidates.push(preferredExitPos);
    }
    if (refVehicle?.entryPointLeft) {
      candidates.push(refVehicle.entryPointLeft);
    }
    // Fallback door offsets around vehicle
    candidates.push(
      { x: vehPos.x + leftX * 1.9, y: vehPos.y, z: vehPos.z + leftZ * 1.9 },
      { x: vehPos.x - leftX * 1.9, y: vehPos.y, z: vehPos.z - leftZ * 1.9 },
    );
    if (refVehicle?.entryPointRight) {
      candidates.push(refVehicle.entryPointRight);
    }
    candidates.push(
      { x: vehPos.x - fwdX * 3.1, y: vehPos.y, z: vehPos.z - fwdZ * 3.1 },
      { x: vehPos.x + fwdX * 3.1, y: vehPos.y, z: vehPos.z + fwdZ * 3.1 },
    );

    const safePos = this.findSafeExitPosition(candidates, vehPos);

    this.inVehicle = false;
    this.currentVehicleId = null;
    this.currentVehicleInfo = null;
    this.velocity.set(0, 0, 0);
    this.knockbackVel.set(0, 0, 0);
    this.grounded = true;
    this.wasGrounded = true;

    this.position.set(safePos.x, safePos.y, safePos.z);
    this.yaw = vehYaw;

    this.rigidBody.setEnabled(true);
    this.collider.setEnabled(true);
    this.rigidBody.setTranslation(
      {
        x: this.position.x,
        y: this.position.y + CAPSULE_CENTER_OFFSET,
        z: this.position.z,
      },
      true,
    );
    this.physics.world.propagateModifiedBodyPositionsToColliders();

    this.mesh.position.copy(this.position);
    this.mesh.rotation.y = this.yaw;
    this.mesh.visible = !this.dead;

    return { x: this.position.x, y: this.position.y, z: this.position.z };
  }

  private findSafeExitPosition(candidates: Vec3[], vehicleCenter: Vec3): Vec3 {
    const limit = this.layout.playableHalfSize - 0.8;
    const identityRot = { x: 0, y: 0, z: 0, w: 1 };

    for (const raw of candidates) {
      const cx = THREE.MathUtils.clamp(raw.x, -limit, limit);
      const cz = THREE.MathUtils.clamp(raw.z, -limit, limit);

      // 1. Raycast downward to find exact sidewalk or road height
      const groundHit = this.physics.raycast(
        { x: cx, y: Math.max(vehicleCenter.y + 2.2, 2.5), z: cz },
        { x: 0, y: -1, z: 0 },
        5.5,
        { collisionGroups: CollisionGroups.WORLD, solid: true },
      );
      const groundY = groundHit ? groundHit.point.y : 0;

      // 2. Ensure there is no solid wall between vehicle center and candidate exit point
      const rayStart = { x: vehicleCenter.x, y: groundY + 0.9, z: vehicleCenter.z };
      const toExitX = cx - rayStart.x;
      const toExitZ = cz - rayStart.z;
      const dist = Math.hypot(toExitX, toExitZ);
      if (dist > 0.15) {
        const wallCheck = this.physics.raycast(
          rayStart,
          { x: toExitX / dist, y: 0, z: toExitZ / dist },
          dist + CAPSULE_RADIUS,
          { collisionGroups: CollisionGroups.WORLD, solid: true },
        );
        if (wallCheck && wallCheck.distance < dist + 0.1) {
          continue;
        }
      }

      // 3. Check full capsule overlap against static walls/buildings/vehicles
      const exitFilter = makeCollisionGroups(
        CollisionGroup.PLAYER,
        CollisionGroup.WORLD | CollisionGroup.VEHICLE,
      );
      const overlap = this.physics.world.intersectionWithShape(
        { x: cx, y: groundY + CAPSULE_CENTER_OFFSET + 0.05, z: cz },
        identityRot,
        this.shapeForOverlap,
        RAPIER.QueryFilterFlags.EXCLUDE_SENSORS,
        exitFilter,
        this.collider,
        this.rigidBody,
      );
      if (!overlap) {
        return { x: cx, y: groundY + 0.02, z: cz };
      }
    }

    // Ultimate fallback: roof of vehicle
    return {
      x: THREE.MathUtils.clamp(vehicleCenter.x, -limit, limit),
      y: Math.max(vehicleCenter.y + 1.35, 1.5),
      z: THREE.MathUtils.clamp(vehicleCenter.z, -limit, limit),
    };
  }

  /**
   * Returns current driving controls mapped from keyboard while in vehicle mode.
   * Positive steer (+1) turns LEFT (+yaw) per src/types.ts convention.
   */
  getVehicleControlInput(): VehicleControlInput {
    if (!this.inputEnabled || this.dead) {
      return { throttle: 0, steer: 0, handbrake: false, hornOrSiren: false };
    }
    const throttle =
      (this.keysDown.has('KeyW') || this.keysDown.has('ArrowUp') ? 1 : 0) -
      (this.keysDown.has('KeyS') || this.keysDown.has('ArrowDown') ? 1 : 0);
    const steer =
      (this.keysDown.has('KeyA') || this.keysDown.has('ArrowLeft') ? 1 : 0) -
      (this.keysDown.has('KeyD') || this.keysDown.has('ArrowRight') ? 1 : 0);
    const handbrake = this.keysDown.has('Space');
    const hornOrSiren = this.keysDown.has('KeyH') || this.keysDown.has('KeyG');

    return { throttle, steer, handbrake, hornOrSiren };
  }

  isInVehicle(): boolean {
    return this.inVehicle;
  }

  getCurrentVehicleId(): string | null {
    return this.currentVehicleId;
  }

  applyDamage(
    amount: number,
    sourceType: 'npc' | 'vehicle' | 'explosion' | 'fall' = 'npc',
    sourcePos?: Vec3,
  ): number {
    if (this.dead || amount <= 0) return 0;

    let remaining = amount;
    if (sourceType !== 'fall' && this.armor > 0) {
      const absorbed = Math.min(this.armor, remaining * 0.72);
      this.armor = Math.max(0, this.armor - absorbed);
      remaining -= absorbed;
    }

    const prevHealth = this.health;
    this.health = Math.max(0, this.health - remaining);
    const applied = prevHealth - this.health;

    this.hitFlashTimer = 0.16;

    if (sourcePos && !this.inVehicle) {
      const dx = this.position.x - sourcePos.x;
      const dz = this.position.z - sourcePos.z;
      const len = Math.hypot(dx, dz);
      if (len > 0.05) {
        const push = Math.min(8.5, 2.2 + amount * 0.08);
        this.applyKnockback({
          x: (dx / len) * push,
          y: sourceType === 'explosion' || sourceType === 'vehicle' ? 3.5 : 0,
          z: (dz / len) * push,
        });
      }
    }

    this.callbacks?.onPlayerDamaged?.(applied, sourceType, sourcePos);

    if (this.health <= 0) {
      this.dead = true;
      this.deathBlend = 0;
      this.isAiming = false;
      this.keysDown.clear();
      if (this.inVehicle) {
        this.exitVehicle();
      }
    }

    return applied;
  }

  applyKnockback(impulse: Vec3): void {
    if (this.inVehicle) return;
    this.knockbackVel.x += impulse.x;
    this.knockbackVel.y = Math.max(this.knockbackVel.y, impulse.y);
    this.knockbackVel.z += impulse.z;
  }

  heal(amount: number): number {
    if (this.dead || amount <= 0) return 0;
    const prev = this.health;
    this.health = Math.min(this.maxHealth, this.health + amount);
    return this.health - prev;
  }

  addArmor(amount: number): number {
    if (this.dead || amount <= 0) return 0;
    const prev = this.armor;
    this.armor = Math.min(this.maxArmor, this.armor + amount);
    return this.armor - prev;
  }

  setPosition(pos: Vec3, yaw?: number): void {
    const limit = this.layout.playableHalfSize - 0.6;
    this.position.set(
      THREE.MathUtils.clamp(pos.x, -limit, limit),
      pos.y,
      THREE.MathUtils.clamp(pos.z, -limit, limit),
    );
    if (yaw !== undefined) {
      this.yaw = yaw;
    }
    this.velocity.set(0, 0, 0);
    this.knockbackVel.set(0, 0, 0);
    this.rigidBody.setTranslation(
      {
        x: this.position.x,
        y: this.position.y + CAPSULE_CENTER_OFFSET,
        z: this.position.z,
      },
      true,
    );
    this.physics.world.propagateModifiedBodyPositionsToColliders();
    this.mesh.position.copy(this.position);
    this.mesh.rotation.y = this.yaw;
  }

  respawn(pos?: Vec3, yaw?: number): void {
    if (this.inVehicle) {
      this.inVehicle = false;
      this.currentVehicleId = null;
      this.currentVehicleInfo = null;
      this.rigidBody.setEnabled(true);
      this.collider.setEnabled(true);
    }

    this.dead = false;
    this.deathBlend = 0;
    this.health = this.maxHealth;
    this.armor = this.initialArmor;
    this.isAiming = false;
    this.hitFlashTimer = 0;
    this.punchTimer = 0;
    this.reloadTimer = 0;
    this.firePoseTimer = 0;
    this.grounded = true;
    this.wasGrounded = true;

    for (let i = 0; i < this.rig.bodyMaterials.length; i++) {
      this.rig.bodyMaterials[i].color.copy(this.rig.baseColors[i]);
    }

    const spawn = pos ?? this.layout.playerSpawn.position;
    const spawnYaw = yaw ?? this.layout.playerSpawn.yaw;
    this.setPosition(spawn, spawnYaw);
    this.mesh.visible = true;
    this.rig.visualRoot.rotation.set(0, 0, 0);
    this.rig.visualRoot.position.set(0, 0, 0);
    this.rig.visualRoot.scale.set(1, 1, 1);
  }

  getPosition(): Vec3 {
    return { x: this.position.x, y: this.position.y, z: this.position.z };
  }

  getPositionVec3(target = new THREE.Vector3()): THREE.Vector3 {
    return target.copy(this.position);
  }

  getYaw(): number {
    return this.yaw;
  }

  getVelocity(): Vec3 {
    return { x: this.velocity.x, y: this.velocity.y, z: this.velocity.z };
  }

  isGrounded(): boolean {
    return this.grounded;
  }

  getHealth(): number {
    return this.health;
  }

  getMaxHealth(): number {
    return this.maxHealth;
  }

  getArmor(): number {
    return this.armor;
  }

  getMaxArmor(): number {
    return this.maxArmor;
  }

  isAlive(): boolean {
    return !this.dead;
  }

  dispose(): void {
    if (this.keyboardAttached && typeof window !== 'undefined') {
      window.removeEventListener('keydown', this.onKeyDown);
      window.removeEventListener('keyup', this.onKeyUp);
      window.removeEventListener('blur', this.onWindowBlur);
      this.keyboardAttached = false;
    }
    this.scene.remove(this.mesh);
    this.physics.removeRigidBody(this.rigidBody);
    this.physics.world.removeCharacterController(this.characterController);
    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
  }
}
