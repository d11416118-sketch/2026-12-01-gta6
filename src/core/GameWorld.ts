import * as THREE from 'three';
import { SoundEngine } from '../audio/SoundEngine';
import { CameraMode, CameraRig } from '../camera/CameraRig';
import { WeaponSystem } from '../combat/WeaponSystem';
import { NpcSystem } from '../entities/NpcSystem';
import { PlayerController } from '../entities/PlayerController';
import { ExternalObstacle, VehicleSystem } from '../entities/VehicleSystem';
import { WantedDispatchCallbacks, WantedSystem } from '../gameplay/WantedSystem';
import {
  CollisionImpactEvent,
  ExplosionEvent,
  GameStats,
  HudState,
  SubsystemCallbacks,
  Vec3,
  WeaponHitEvent,
} from '../types';
import { HudOverlay } from '../ui/HudOverlay';
import { CityBuilder } from '../world/CityBuilder';
import { CityLayout } from '../world/CityLayout';
import { PropsManager } from '../world/PropsManager';
import { PhysicsWorld } from './PhysicsWorld';

function createInitialStats(): GameStats {
  return {
    kills: 0,
    carsHijacked: 0,
    vehiclesDestroyed: 0,
    distanceDrivenM: 0,
    maxWantedReached: 0,
    shotsFired: 0,
  };
}

export class GameWorld {
  readonly container: HTMLElement;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly renderer: THREE.WebGLRenderer;
  readonly physics: PhysicsWorld;
  readonly layout: CityLayout;

  readonly cityBuilder: CityBuilder;
  readonly propsManager: PropsManager;
  readonly vehicleSystem: VehicleSystem;
  readonly npcSystem: NpcSystem;
  readonly wantedSystem: WantedSystem;
  readonly player: PlayerController;
  readonly cameraRig: CameraRig;
  readonly weaponSystem: WeaponSystem;
  readonly sound: SoundEngine;
  readonly hud: HudOverlay;

  private readonly sunLight: THREE.DirectionalLight;
  private readonly obstaclesScratch: ExternalObstacle[] = [];

  private rafId: number | null = null;
  private lastFrameTimeMs = 0;
  private simTimeSec = 0;
  private disposed = false;

  private started = false;
  private paused = false;
  private gameOver = false;
  private cash = 250;
  private stats: GameStats = createInitialStats();

  private playerRamCooldown = 0;
  private lastCollisionSoundAt = -10;
  private hornWasDown = false;
  private wasPointerLocked = false;
  private justUnlockedAt = -1000;

  private constructor(
    container: HTMLElement,
    physics: PhysicsWorld,
    layout: CityLayout,
  ) {
    this.container = container;
    this.physics = physics;
    this.layout = layout;

    const width = Math.max(1, container.clientWidth || window.innerWidth);
    const height = Math.max(1, container.clientHeight || window.innerHeight);

    // 1. Scene, Sky, Fog, Lights
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#7ec8f2');
    this.scene.fog = new THREE.Fog('#8fd3f4', 95, 250);

    this.camera = new THREE.PerspectiveCamera(60, width / height, 0.15, 420);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.domElement.className = 'game-canvas';
    this.container.appendChild(this.renderer.domElement);

    const hemiLight = new THREE.HemisphereLight('#dff4ff', '#3a4654', 0.92);
    this.scene.add(hemiLight);

    this.sunLight = new THREE.DirectionalLight('#fff2d6', 2.1);
    this.sunLight.position.set(62, 88, 52);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 10;
    this.sunLight.shadow.camera.far = 230;
    const shadowHalf = 58;
    this.sunLight.shadow.camera.left = -shadowHalf;
    this.sunLight.shadow.camera.right = shadowHalf;
    this.sunLight.shadow.camera.top = shadowHalf;
    this.sunLight.shadow.camera.bottom = -shadowHalf;
    this.sunLight.shadow.bias = -0.0005;
    this.sunLight.shadow.normalBias = 0.03;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    const rimLight = new THREE.DirectionalLight('#8ac8eb', 0.45);
    rimLight.position.set(-65, 45, -55);
    this.scene.add(rimLight);

    // 2. Build shared subsystem callbacks
    const sharedCallbacks: SubsystemCallbacks = {
      onWeaponFire: (weaponId, shooterType, origin) => {
        const pPos = this.player.getPosition();
        const dist = Math.hypot(origin.x - pPos.x, origin.z - pPos.z);
        if (shooterType === 'player' || dist < 52) {
          this.sound.playWeaponShot(weaponId);
        }
        if (shooterType === 'player') {
          this.player.triggerFireAnimation(weaponId);
          this.hud.triggerFireRecoil();
          this.stats.shotsFired++;
          this.cameraRig.addShake(
            weaponId === 'shotgun' ? 0.28 : weaponId === 'fists' ? 0.06 : 0.11,
          );
          this.npcSystem.notifyGunfire(origin, 'player', weaponId === 'fists' ? 10 : 28);
          if (weaponId !== 'fists') {
            this.wantedSystem.reportCrime('gunfire', origin);
          }
        }
      },

      onWeaponHit: (hit) => {
        this.handleWeaponHit(hit);
      },

      onWeaponEmpty: () => {
        this.sound.playWeaponEmpty();
      },

      onWeaponReload: () => {
        this.sound.playWeaponReload();
      },

      onExplosion: (event) => {
        this.handleExplosion(event);
      },

      onVehicleImpact: (event) => {
        this.handleVehicleImpact(event);
      },

      onCrime: (crime, position, victimId) => {
        this.wantedSystem.reportCrime(crime, position, victimId);
      },

      onNpcKilled: (_npc, killerType) => {
        if (killerType === 'player' || killerType === 'vehicle' || killerType === 'explosion') {
          this.stats.kills++;
        }
      },

      onPlayerDamaged: (amount, sourceType, sourcePos) => {
        this.player.applyDamage(amount, sourceType, sourcePos);
      },

      onPickupCollected: (ev) => {
        if (ev.kind === 'cash') {
          this.cash += ev.amount;
          this.sound.playPickup('cash');
        } else if (ev.kind === 'health') {
          this.player.heal(ev.amount);
          this.sound.playPickup('health');
        } else if (ev.kind === 'armor') {
          this.player.addArmor(ev.amount);
          this.sound.playPickup('armor');
        } else if (ev.kind === 'ammo') {
          this.weaponSystem.addAmmo(ev.weaponId ?? this.weaponSystem.getActiveWeapon(), ev.amount);
          this.sound.playPickup('ammo');
        }
      },

      onWantedChanged: (prevLevel, nextLevel) => {
        this.sound.playWantedChange(nextLevel, prevLevel);
        if (nextLevel > this.stats.maxWantedReached) {
          this.stats.maxWantedReached = nextLevel;
        }
      },

      onBanner: (banner) => {
        this.hud.showBanner(banner);
      },
    };

    const playerCallbacks: SubsystemCallbacks = {
      onPlayerDamaged: (applied, sourceType) => {
        if (applied > 0 || sourceType !== 'fall') {
          this.sound.playPlayerDamage();
          this.hud.triggerDamageFlash();
          this.cameraRig.addShake(sourceType === 'explosion' ? 0.55 : 0.22);
        }
      },
    };

    // 3. Instantiate subsystems
    this.sound = new SoundEngine();

    this.cityBuilder = new CityBuilder(this.scene, this.physics, this.layout, true);
    this.propsManager = new PropsManager(this.scene, this.physics, this.layout, sharedCallbacks, true);

    this.vehicleSystem = new VehicleSystem(this.scene, this.physics, this.layout, sharedCallbacks);
    this.vehicleSystem.spawnInitialVehicles();

    this.npcSystem = new NpcSystem(this.scene, this.physics, this.layout, sharedCallbacks, true);

    const dispatchCallbacks: WantedDispatchCallbacks = {
      spawnPoliceOfficer: (pos, yaw) => {
        this.npcSystem.spawnPoliceOfficer(pos, yaw, true);
      },
      deployOfficersFromCruiser: (pos, yaw, count) => {
        this.npcSystem.deployOfficersFromCruiser(pos, yaw, count);
      },
      spawnPoliceCruiser: (pos, yaw, nodeId) => {
        const veh = this.vehicleSystem.spawnVehicle({
          type: 'police',
          position: pos,
          yaw,
          driver: 'police',
          startNodeId: nodeId,
        });
        return veh.id;
      },
      syncPoliceTargets: (wantedLevel, lastKnownPos, playerPos) => {
        this.npcSystem.syncPoliceTargets(wantedLevel, lastKnownPos, playerPos);
        this.vehicleSystem.setPolicePursuitTarget(
          wantedLevel > 0 ? (lastKnownPos ?? playerPos) : null,
        );
      },
      clearPoliceAlert: () => {
        this.npcSystem.clearPoliceAlert();
        this.vehicleSystem.setPolicePursuitTarget(null);
      },
    };

    this.wantedSystem = new WantedSystem(
      this.layout,
      sharedCallbacks,
      dispatchCallbacks,
      this.physics,
    );

    this.player = new PlayerController({
      scene: this.scene,
      physics: this.physics,
      layout: this.layout,
      callbacks: playerCallbacks,
      maxHealth: 100,
      maxArmor: 100,
      initialArmor: 50,
      attachKeyboard: true,
    });

    this.cameraRig = new CameraRig({
      camera: this.camera,
      physics: this.physics,
      domElement: this.renderer.domElement,
      initialYaw: this.layout.playerSpawn.yaw,
      initialPitch: -0.18,
    });

    this.weaponSystem = new WeaponSystem({
      scene: this.scene,
      physics: this.physics,
      callbacks: sharedCallbacks,
      domElement: this.renderer.domElement,
      applyImpulseToDynamicBodies: false,
      onWeaponSwitch: (weaponId) => {
        this.player.setActiveWeapon(weaponId);
      },
      onReloadStart: (_weaponId, durationSec) => {
        this.player.triggerReloadAnimation(durationSec);
      },
    });

    this.player.setActiveWeapon(this.weaponSystem.getActiveWeapon());

    this.hud = new HudOverlay(this.container, this.layout, {
      onPlayClick: () => this.startGame(),
      onResumeClick: () => this.setPaused(false),
      onRestartClick: () => this.restart(),
      onMuteToggle: () => this.toggleMute(),
    });

    // 4. Populate Rapier broadphase before the very first frame raycasts
    this.physics.stepOnce();
    this.vehicleSystem.syncMeshes(0);
    this.updateSunShadowTarget(this.player.getPosition());
    this.cameraRig.update(0, {
      position: this.player.getPosition(),
      mode: 'walking',
      instantSnap: true,
    });

    // Start in showcase mode until user clicks Play
    this.applyInputEnabledState();
    this.bindGlobalListeners();
    this.hud.update(this.buildHudState(null), 0);
    this.renderer.render(this.scene, this.camera);
  }

  static async create(container: HTMLElement): Promise<GameWorld> {
    const physics = await PhysicsWorld.create({ x: 0, y: -9.81, z: 0 });
    const layout = new CityLayout();
    return new GameWorld(container, physics, layout);
  }

  start(): void {
    if (this.rafId !== null || this.disposed) return;
    this.lastFrameTimeMs = performance.now();
    const tick = (nowMs: number) => {
      if (this.disposed) return;
      const dt = Math.min(0.05, Math.max(0.001, (nowMs - this.lastFrameTimeMs) / 1000));
      this.lastFrameTimeMs = nowMs;
      this.frame(dt);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  startGame(): void {
    if (this.disposed) return;
    void this.sound.unlock();
    this.started = true;
    this.paused = false;
    this.gameOver = false;
    this.cameraRig.setYawPitch(this.layout.playerSpawn.yaw, -0.18);
    this.cameraRig.update(0, {
      position: this.player.getPosition(),
      mode: 'walking',
      instantSnap: true,
    });
    this.applyInputEnabledState();
    this.hud.showBanner({
      text: '箱庭世界已啟動 — 自由探索、駕駛或觸發追逐戰',
      tone: 'info',
      duration: 3.0,
    });
  }

  setPaused(paused: boolean): void {
    if (!this.started || this.gameOver || this.paused === paused) return;
    this.paused = paused;
    this.applyInputEnabledState();
    if (paused) {
      this.silenceContinuousAudio();
      this.exitPointerLockIfActive();
    }
  }

  toggleMute(): boolean {
    const muted = this.sound.toggleMuted();
    this.hud.showBanner({
      text: muted ? '音效已靜音' : '音效已開啟',
      tone: 'info',
      duration: 1.4,
    });
    return muted;
  }

  restart(): void {
    if (this.disposed) return;
    void this.sound.unlock();
    this.silenceContinuousAudio();

    if (this.player.isInVehicle()) {
      const vehId = this.player.getCurrentVehicleId();
      if (vehId) this.vehicleSystem.setDriver(vehId, null);
      this.player.exitVehicle();
    }

    this.player.respawn();
    this.weaponSystem.reset();
    this.player.setActiveWeapon(this.weaponSystem.getActiveWeapon());
    this.vehicleSystem.reset();
    this.propsManager.reset();
    this.npcSystem.reset();
    this.wantedSystem.reset();

    this.physics.stepOnce();
    this.vehicleSystem.syncMeshes(0);

    this.started = true;
    this.paused = false;
    this.gameOver = false;
    this.cash = 250;
    this.stats = createInitialStats();
    this.playerRamCooldown = 0;

    this.cameraRig.setYawPitch(this.layout.playerSpawn.yaw, -0.18);
    this.cameraRig.update(0, {
      position: this.player.getPosition(),
      mode: 'walking',
      instantSnap: true,
    });

    this.applyInputEnabledState();
    this.hud.showBanner({
      text: '已重新進入箱庭世界',
      tone: 'info',
      duration: 2.2,
    });
  }

  private frame(dt: number): void {
    if (!this.started) {
      this.stepShowcaseWorld(dt);
      return;
    }

    if (this.paused) {
      this.silenceContinuousAudio();
      this.hud.update(this.buildHudState(null), dt);
      this.renderer.render(this.scene, this.camera);
      return;
    }

    this.simTimeSec += dt;
    if (this.playerRamCooldown > 0) {
      this.playerRamCooldown = Math.max(0, this.playerRamCooldown - dt);
    }

    // 1. Check death -> Wasted transition
    if (!this.player.isAlive() && !this.gameOver) {
      this.handlePlayerWasted();
    }

    // 2. Driving control feed & destroyed-vehicle ejection check
    let activeVehicle = this.player.isInVehicle() ? this.vehicleSystem.getPlayerVehicle() : null;
    if (this.player.isInVehicle()) {
      if (!activeVehicle || activeVehicle.isDestroyed) {
        this.handleVehicleExit();
        activeVehicle = null;
      } else {
        const driveInput = this.player.getVehicleControlInput();
        this.vehicleSystem.setPlayerInput(driveInput);

        const hornDown = Boolean(driveInput.hornOrSiren);
        if (hornDown && !this.hornWasDown) {
          const sirenOn = this.vehicleSystem.togglePlayerHornOrSiren();
          if (activeVehicle.type === 'police') {
            this.hud.showBanner({
              text: sirenOn ? '警笛已開啟' : '警笛已關閉',
              tone: 'info',
              duration: 1.4,
            });
          }
        }
        this.hornWasDown = hornDown;
        this.sound.updateHorn(hornDown && activeVehicle.type !== 'police');
      }
    } else {
      this.hornWasDown = false;
      this.sound.updateHorn(false);
    }

    // 3. Fixed-timestep Rapier physics + vehicle suspension forces
    this.physics.step(dt, (fixedDt) => {
      this.vehicleSystem.fixedUpdate(fixedDt);
    });

    // 4. Player locomotion or pose sync inside vehicle
    if (this.player.isInVehicle()) {
      const updatedVeh = this.vehicleSystem.getPlayerVehicle();
      if (updatedVeh) {
        this.player.syncVehiclePose(updatedVeh);
        this.stats.distanceDrivenM += Math.abs(updatedVeh.speedKmh / 3.6) * dt;
        activeVehicle = updatedVeh;
      }
    } else {
      this.player.update(dt, this.cameraRig.getYaw(), {
        isAiming: this.weaponSystem.isAiming(),
        aimPitch: this.cameraRig.getPitch(),
      });
    }

    const playerPos = this.player.getPosition();

    // 5. Third-person camera update (anti-clipping + OTS / driving transitions)
    const cameraMode: CameraMode = this.player.isInVehicle()
      ? 'driving'
      : this.weaponSystem.isAiming()
        ? 'aiming'
        : 'walking';

    this.cameraRig.update(dt, {
      position: playerPos,
      mode: cameraMode,
      vehicleSpeedKmh: activeVehicle?.speedKmh ?? 0,
      vehicleYaw: activeVehicle?.yaw,
    });

    // 6. Weapons, ballistics & recoil feedback
    const aimRay = this.cameraRig.getAimRay();
    const muzzle = this.player.getMuzzleWorldPosition();
    const eye = this.player.getEyePosition();

    this.weaponSystem.update(dt, {
      cameraOrigin: aimRay.origin,
      cameraDirection: aimRay.direction,
      muzzleOrigin: { x: muzzle.x, y: muzzle.y, z: muzzle.z },
      meleeOrigin: { x: eye.x, y: eye.y, z: eye.z },
      inVehicle: this.player.isInVehicle(),
      enabled: !this.gameOver && !this.paused,
      excludeCollider: this.player.collider,
      excludeEntityIds: ['player'],
    });

    const recoilKick = this.weaponSystem.consumeRecoilKick();
    if (recoilKick > 0) {
      this.cameraRig.addRecoilKick(recoilKick);
    }

    // 7. World visuals, props, AI traffic, NPCs & Wanted system
    this.cityBuilder.update(dt, this.simTimeSec);
    this.propsManager.update(dt);

    const allNpcs = this.npcSystem.getNpcs();
    this.obstaclesScratch.length = 0;
    if (!this.player.isInVehicle() && this.player.isAlive()) {
      this.obstaclesScratch.push({ x: playerPos.x, z: playerPos.z, radius: 0.45 });
    }
    for (const npc of allNpcs) {
      if (npc.isAlive) {
        this.obstaclesScratch.push({ x: npc.position.x, z: npc.position.z, radius: 0.42 });
      }
    }

    this.vehicleSystem.update(dt, this.simTimeSec, this.obstaclesScratch);

    const allVehicles = this.vehicleSystem.getAllVehicles();
    const policeNpcs = this.npcSystem.getPoliceNpcs();
    const policeVehicles = allVehicles.filter(
      (v) => v.type === 'police' && v.driver === 'police' && !v.isDestroyed,
    );

    const wantedState = this.wantedSystem.update(dt, {
      playerPos,
      playerAlive: this.player.isAlive(),
      playerInVehicle: this.player.isInVehicle(),
      policeNpcs,
      policeVehicles,
      hasPoliceLineOfSight: this.npcSystem.hasPoliceLineOfSight(playerPos, 48),
    });

    this.npcSystem.update(dt, this.simTimeSec, playerPos, {
      playerAlive: this.player.isAlive(),
      playerVelocity: this.player.getVelocity(),
      playerVehicleId: this.player.getCurrentVehicleId(),
      vehicles: allVehicles,
      wantedLevel: wantedState.level,
      lastKnownPlayerPos: wantedState.lastKnownPlayerPos,
      onVehicleDamaged: (vehId, amount, point) => {
        this.vehicleSystem.applyDamage(vehId, amount, point, 'weapon');
      },
    });

    // 8. Continuous audio loops
    const vehAudio = this.vehicleSystem.getAudioState(playerPos);
    const activeVehType = activeVehicle?.type ?? 'sedan';
    this.sound.updateEngine(
      vehAudio.inVehicle && !this.gameOver,
      vehAudio.speedKmh,
      vehAudio.throttle,
      activeVehType,
    );
    this.sound.updateTireScreech(
      vehAudio.inVehicle && vehAudio.isDrifting ? Math.min(1, Math.abs(vehAudio.speedKmh) / 45) : 0,
    );
    this.sound.updatePoliceSiren(
      vehAudio.anySirenActive && vehAudio.nearestSirenDist < 95,
      vehAudio.nearestSirenDist,
    );

    // 9. Context prompt, shadow follow, HUD & render
    const promptText = this.computePromptText(playerPos, activeVehicle);
    this.updateSunShadowTarget(playerPos);
    this.hud.update(this.buildHudState(promptText), dt);
    this.renderer.render(this.scene, this.camera);
  }

  private stepShowcaseWorld(dt: number): void {
    this.simTimeSec += dt;
    this.physics.step(dt, (fixedDt) => {
      this.vehicleSystem.fixedUpdate(fixedDt);
    });
    this.cityBuilder.update(dt, this.simTimeSec);
    this.propsManager.update(dt);
    this.vehicleSystem.update(dt, this.simTimeSec, []);
    this.npcSystem.update(dt, this.simTimeSec, this.player.getPosition(), {
      playerAlive: true,
      vehicles: this.vehicleSystem.getAllVehicles(),
      wantedLevel: 0,
    });

    const showcaseYaw = this.layout.playerSpawn.yaw + Math.sin(this.simTimeSec * 0.18) * 0.35;
    this.cameraRig.setYawPitch(showcaseYaw, -0.2);
    this.cameraRig.update(dt, {
      position: this.player.getPosition(),
      mode: 'walking',
    });

    this.hud.update(this.buildHudState(null), dt);
    this.renderer.render(this.scene, this.camera);
  }

  private handleWeaponHit(hit: WeaponHitEvent): void {
    if (hit.shooterType === 'npc') {
      if (hit.targetType === 'prop') {
        this.propsManager.handleWeaponHit(hit);
      }
      return;
    }

    if (hit.targetType === 'npc') {
      const prevAlive = this.npcSystem.getNpcById(hit.targetId)?.isAlive ?? false;
      this.npcSystem.handleWeaponHit(hit);
      const nowAlive = this.npcSystem.getNpcById(hit.targetId)?.isAlive ?? false;
      const isKill = prevAlive && !nowAlive;
      this.hud.triggerHitmarker(isKill);
      this.sound.playHitmarker(isKill);
      if (hit.weaponId === 'fists') {
        this.sound.playMeleeHit();
      }
    } else if (hit.targetType === 'prop') {
      this.propsManager.handleWeaponHit(hit);
      if (hit.weaponId === 'fists') {
        this.sound.playMeleeHit();
      }
    } else if (hit.targetType === 'vehicle') {
      this.vehicleSystem.applyDamage(hit.targetId, hit.damage, hit.point, 'weapon');
      this.hud.triggerHitmarker(false);
      this.sound.playHitmarker(false);
      if (hit.weaponId === 'fists') {
        this.sound.playMeleeHit();
      }
      const veh = this.vehicleSystem.getVehicle(hit.targetId);
      if (veh && (veh.driver === 'ai' || veh.driver === 'police' || veh.type === 'police')) {
        this.wantedSystem.reportCrime('assault', hit.point, veh.id, {
          isPoliceVehicle: veh.type === 'police',
        });
      }
    }
  }

  private handleExplosion(event: ExplosionEvent): void {
    const playerPos = this.player.getPosition();
    const dist = Math.hypot(
      event.origin.x - playerPos.x,
      event.origin.y - playerPos.y,
      event.origin.z - playerPos.z,
    );

    this.sound.playExplosion(dist);
    this.cameraRig.addExplosionShake(event.origin, 54, 0.92);
    this.propsManager.handleExplosion(event);
    this.npcSystem.notifyExplosion(event);
    this.vehicleSystem.applyExplosion(
      event.origin,
      event.radius,
      event.maxDamage,
      event.sourceId,
    );

    if (dist < event.radius && this.player.isAlive()) {
      const falloff = 1 - dist / event.radius;
      const dmg = event.maxDamage * 0.72 * falloff;
      if (dmg > 1) {
        this.player.applyDamage(dmg, 'explosion', event.origin);
      }
    }

    if (event.source === 'vehicle') {
      this.stats.vehiclesDestroyed++;
      if (dist < 46) {
        this.wantedSystem.reportCrime('vehicle_destruction', event.origin, event.sourceId);
      }
    }
  }

  private handleVehicleImpact(event: CollisionImpactEvent): void {
    const playerPos = this.player.getPosition();
    const dist = Math.hypot(
      event.position.x - playerPos.x,
      event.position.z - playerPos.z,
    );
    const playerVehId = this.player.getCurrentVehicleId();

    const involvesPlayer =
      event.entityA?.entityType === 'player' ||
      event.entityB?.entityType === 'player' ||
      (playerVehId !== null &&
        (event.entityA?.entityId === playerVehId || event.entityB?.entityId === playerVehId));

    if ((involvesPlayer || dist < 44) && this.simTimeSec - this.lastCollisionSoundAt > 0.14) {
      this.lastCollisionSoundAt = this.simTimeSec;
      const atten = involvesPlayer ? 1 : Math.max(0.18, 1 - dist / 46);
      this.sound.playCollision(event.speedDelta * atten);
      if (involvesPlayer && event.speedDelta > 7.5) {
        this.cameraRig.addShake(Math.min(0.45, (event.speedDelta - 7) * 0.032));
      }
    }

    // Apply ram damage to on-foot player if struck by another vehicle
    const hitPlayerOnFoot =
      !this.player.isInVehicle() &&
      this.player.isAlive() &&
      (event.entityA?.entityType === 'player' || event.entityB?.entityType === 'player');

    if (hitPlayerOnFoot && event.speedDelta > 4.2 && this.playerRamCooldown <= 0) {
      this.playerRamCooldown = 0.55;
      const ramDamage = Math.min(48, (event.speedDelta - 3.2) * 4.4);
      this.player.applyDamage(ramDamage, 'vehicle', event.position);
    }

    // Report collision against police cruiser by player vehicle
    if (playerVehId && event.speedDelta > 8.5) {
      const otherEntity =
        event.entityA?.entityId === playerVehId
          ? event.entityB
          : event.entityB?.entityId === playerVehId
            ? event.entityA
            : null;
      if (otherEntity?.entityType === 'vehicle') {
        const otherVeh = this.vehicleSystem.getVehicle(otherEntity.entityId);
        if (otherVeh && (otherVeh.type === 'police' || otherVeh.driver === 'police')) {
          this.wantedSystem.reportCrime('assault', event.position, otherVeh.id, {
            isPoliceVehicle: true,
          });
        }
      }
    }
  }

  private handleToggleVehicle(): void {
    if (!this.started || this.paused || this.gameOver) return;

    if (this.player.isInVehicle()) {
      this.handleVehicleExit();
      return;
    }

    const pos = this.player.getPosition();
    const nearest = this.vehicleSystem.findNearestEnterableVehicle(pos, 3.8);
    if (!nearest) return;

    const prevDriver = nearest.vehicle.driver;
    const res = this.vehicleSystem.setDriver(nearest.vehicle.id, 'player');
    if (!res.ok || !res.vehicle) return;

    this.player.enterVehicle(res.vehicle);
    this.weaponSystem.setAiming(false);

    if (prevDriver === 'ai' || prevDriver === 'police' || res.vehicle.type === 'police') {
      this.stats.carsHijacked++;
      this.wantedSystem.reportCrime('carjack', res.vehicle.position, res.vehicle.id, {
        isPoliceVehicle: res.vehicle.type === 'police',
      });
      this.npcSystem.notifyGunfire(res.vehicle.position, 'player', 14);
      this.hud.showBanner({
        text: `已奪取 ${res.vehicle.labelZh}`,
        tone: 'warning',
        duration: 1.8,
      });
    } else {
      this.hud.showBanner({
        text: `正在駕駛 ${res.vehicle.labelZh}`,
        tone: 'info',
        duration: 1.5,
      });
    }
  }

  private handleVehicleExit(): void {
    const vehId = this.player.getCurrentVehicleId();
    const veh = vehId ? this.vehicleSystem.getVehicle(vehId) : null;
    const preferredExit = vehId ? (this.vehicleSystem.getSafeExitPosition(vehId) ?? undefined) : undefined;

    if (vehId) {
      this.vehicleSystem.setDriver(vehId, null);
    }

    this.player.exitVehicle(preferredExit, veh ?? undefined);
    this.sound.updateEngine(false, 0, 0);
    this.sound.updateTireScreech(0);
    this.sound.updateHorn(false);
  }

  private handlePlayerWasted(): void {
    this.gameOver = true;
    const playerVeh = this.vehicleSystem.getPlayerVehicle();
    if (playerVeh) {
      this.vehicleSystem.setDriver(playerVeh.id, null);
    }
    this.silenceContinuousAudio();
    this.sound.playWasted();
    this.applyInputEnabledState();
    this.exitPointerLockIfActive();
    this.hud.showBanner({
      text: 'WASTED / 重傷倒地',
      tone: 'danger',
      duration: 4.0,
    });
  }

  private computePromptText(
    playerPos: Vec3,
    activeVehicle: ReturnType<VehicleSystem['getPlayerVehicle']>,
  ): string | null {
    if (this.gameOver || this.paused || !this.started) return null;

    if (activeVehicle) {
      const hornHint = activeVehicle.type === 'police' ? '[H] 警笛' : '[H] 喇叭';
      const exitLabel = Math.abs(activeVehicle.speedKmh) > 35 ? '[F] 跳車' : '[F] 下車';
      return `${exitLabel}  |  ${hornHint}  |  [Space] 手煞甩尾`;
    }

    const nearest = this.vehicleSystem.findNearestEnterableVehicle(playerPos, 3.8);
    if (nearest) {
      const action =
        nearest.vehicle.driver === 'ai' || nearest.vehicle.driver === 'police' ? '搶車' : '駕駛';
      return `[F] ${action} — ${nearest.vehicle.labelZh}`;
    }

    const wState = this.weaponSystem.getState();
    const activeWep = wState.activeWeapon;
    if (
      activeWep !== 'fists' &&
      !wState.isReloading &&
      wState.ammoInMag[activeWep] === 0 &&
      wState.ammoReserve[activeWep] > 0
    ) {
      return '[R] 換彈';
    }

    return null;
  }

  private buildHudState(promptText: string | null): HudState {
    const weaponState = this.weaponSystem.getState();
    const activeId = weaponState.activeWeapon;
    const wanted = this.wantedSystem.getState();
    const playerPos = this.player.getPosition();
    const activeVeh = this.player.isInVehicle() ? this.vehicleSystem.getPlayerVehicle() : null;

    const minimapEntities = [
      ...this.vehicleSystem.getMinimapEntities(),
      ...this.npcSystem.getMinimapEntities(),
    ];

    return {
      started: this.started,
      health: this.player.getHealth(),
      maxHealth: this.player.getMaxHealth(),
      armor: this.player.getArmor(),
      maxArmor: this.player.getMaxArmor(),
      cash: this.cash,
      wantedLevel: wanted.level,
      wantedProgress: wanted.progress,
      wantedFlashing: wanted.flashing,
      activeWeapon: activeId,
      ammoInMag: weaponState.ammoInMag[activeId],
      ammoReserve: weaponState.ammoReserve[activeId],
      isReloading: weaponState.isReloading,
      reloadProgress: weaponState.reloadProgress,
      isAiming: weaponState.isAiming,
      crosshairSpread: weaponState.spreadAngle,
      inVehicle: activeVeh !== null,
      vehicleSpeedKmh: activeVeh?.speedKmh ?? 0,
      vehicleName: activeVeh?.labelZh ?? '',
      vehicleHealth: activeVeh?.health ?? 0,
      vehicleMaxHealth: activeVeh?.maxHealth ?? 100,
      vehicleSirenActive: activeVeh?.sirenActive ?? false,
      promptText,
      playerPos,
      playerYaw: this.player.getYaw(),
      cameraYaw: this.cameraRig.getYaw(),
      minimapEntities,
      gameOver: this.gameOver,
      paused: this.paused,
      soundMuted: this.sound.isMuted(),
      kills: this.stats.kills,
      stats: { ...this.stats },
    };
  }

  private applyInputEnabledState(): void {
    const activePlay = this.started && !this.paused && !this.gameOver;
    this.player.setInputEnabled(activePlay);
    this.weaponSystem.setEnabled(activePlay);
    this.cameraRig.setInputEnabled(this.started && !this.paused);
  }

  private silenceContinuousAudio(): void {
    this.sound.updateEngine(false, 0, 0);
    this.sound.updateTireScreech(0);
    this.sound.updatePoliceSiren(false);
    this.sound.updateHorn(false);
  }

  private exitPointerLockIfActive(): void {
    if (typeof document !== 'undefined' && document.pointerLockElement === this.renderer.domElement) {
      document.exitPointerLock?.();
    }
  }

  private updateSunShadowTarget(center: Vec3): void {
    // Snap shadow anchor to 0.5m texel grid to prevent shadow edge shimmering
    const snapX = Math.round(center.x * 2) * 0.5;
    const snapZ = Math.round(center.z * 2) * 0.5;
    this.sunLight.target.position.set(snapX, 0, snapZ);
    this.sunLight.position.set(snapX + 62, 88, snapZ + 52);
    this.sunLight.target.updateMatrixWorld();
  }

  // ---- Event Listeners ----

  private readonly onResize = (): void => {
    const width = Math.max(1, this.container.clientWidth || window.innerWidth);
    const height = Math.max(1, this.container.clientHeight || window.innerHeight);
    this.renderer.setSize(width, height);
    this.cameraRig.resize(width / height);
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    if (e.repeat) return;

    if (e.code === 'KeyM') {
      this.toggleMute();
      return;
    }

    if (e.code === 'KeyP') {
      if (this.started && !this.gameOver) {
        this.setPaused(!this.paused);
      }
      return;
    }

    if (e.code === 'Escape') {
      if (performance.now() - this.justUnlockedAt < 180) {
        return;
      }
      if (this.started && !this.gameOver) {
        this.setPaused(!this.paused);
      }
      return;
    }

    if (e.code === 'KeyF') {
      this.handleToggleVehicle();
      return;
    }

    if (e.code === 'KeyL' && this.started && !this.paused && !this.gameOver && this.player.isInVehicle()) {
      this.vehicleSystem.toggleHeadlights();
    }
  };

  private readonly onCanvasClick = (): void => {
    if (!this.started || this.paused || this.gameOver) return;
    void this.sound.unlock();
    if (!this.cameraRig.isPointerLocked()) {
      this.cameraRig.requestPointerLock();
    }
  };

  private readonly onPointerLockChange = (): void => {
    const nowLocked =
      typeof document !== 'undefined' && document.pointerLockElement === this.renderer.domElement;
    if (this.wasPointerLocked && !nowLocked) {
      this.justUnlockedAt = performance.now();
      if (this.started && !this.gameOver && !this.paused) {
        this.setPaused(true);
      }
    }
    this.wasPointerLocked = nowLocked;
  };

  private bindGlobalListeners(): void {
    window.addEventListener('resize', this.onResize);
    window.addEventListener('keydown', this.onKeyDown);
    this.renderer.domElement.addEventListener('click', this.onCanvasClick);
    document.addEventListener('pointerlockchange', this.onPointerLockChange);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.stop();

    window.removeEventListener('resize', this.onResize);
    window.removeEventListener('keydown', this.onKeyDown);
    this.renderer.domElement.removeEventListener('click', this.onCanvasClick);
    document.removeEventListener('pointerlockchange', this.onPointerLockChange);

    this.hud.dispose();
    this.weaponSystem.dispose();
    this.cameraRig.dispose();
    this.player.dispose();
    this.npcSystem.dispose();
    this.vehicleSystem.dispose();
    this.propsManager.dispose();
    this.cityBuilder.dispose();
    this.sound.dispose();
    this.physics.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
