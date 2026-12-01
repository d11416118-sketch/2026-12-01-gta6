/**
 * Procedural Web Audio API synthesizer for the miniature GTA sandbox.
 * Zero external audio assets or project type dependencies required.
 */

export type SoundWeaponId = 'fists' | 'pistol' | 'smg' | 'shotgun' | string;
export type SoundVehicleType = 'sedan' | 'sports' | 'taxi' | 'police' | string;

export class SoundEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;
  private softClipCurve: Float32Array<ArrayBuffer> | null = null;

  private muted = false;
  private disposed = false;

  // Continuous vehicle engine nodes
  private engineActive = false;
  private engineGain: GainNode | null = null;
  private engineFilter: BiquadFilterNode | null = null;
  private engineOscMain: OscillatorNode | null = null;
  private engineOscSub: OscillatorNode | null = null;

  // Continuous tire screech nodes
  private screechGain: GainNode | null = null;
  private screechFilter: BiquadFilterNode | null = null;
  private screechSource: AudioBufferSourceNode | null = null;

  // Continuous police siren nodes
  private sirenGain: GainNode | null = null;
  private sirenFilter: BiquadFilterNode | null = null;
  private sirenOsc: OscillatorNode | null = null;
  private sirenPhase = 0;

  // Continuous car horn nodes
  private hornGain: GainNode | null = null;
  private hornOscA: OscillatorNode | null = null;
  private hornOscB: OscillatorNode | null = null;

  private lastUpdateTime = 0;
  private readonly unlockHandler: () => void;

  constructor() {
    this.unlockHandler = () => {
      void this.unlock();
    };
    if (typeof window !== 'undefined') {
      window.addEventListener('pointerdown', this.unlockHandler, { capture: true, passive: true });
      window.addEventListener('keydown', this.unlockHandler, { capture: true, passive: true });
      window.addEventListener('touchstart', this.unlockHandler, { capture: true, passive: true });
    }
  }

  /**
   * Initialize or resume the Web Audio context on user interaction.
   */
  public async unlock(): Promise<void> {
    if (this.disposed || typeof window === 'undefined') return;

    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;

      this.ctx = new AudioCtx();

      this.compressor = this.ctx.createDynamicsCompressor();
      this.compressor.threshold.value = -14;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 6;
      this.compressor.attack.value = 0.004;
      this.compressor.release.value = 0.16;

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : 0.72;

      this.compressor.connect(this.masterGain);
      this.masterGain.connect(this.ctx.destination);

      this.noiseBuffer = this.createNoiseBuffer(this.ctx, 2.0);
      this.softClipCurve = this.createSoftClipCurve(256);

      this.initContinuousLoops();
    }

    if (this.ctx.state === 'suspended') {
      try {
        await this.ctx.resume();
      } catch {
        // Ignore resume failure if not inside an active user gesture
      }
    }
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.ctx && this.masterGain) {
      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setTargetAtTime(muted ? 0 : 0.72, now, 0.03);
    }
  }

  public toggleMuted(): boolean {
    this.setMuted(!this.muted);
    return this.muted;
  }

  /**
   * Update continuous vehicle engine loop. Pass active=false when exiting vehicle.
   */
  public updateEngine(
    active: boolean,
    speedKmh: number,
    throttle: number,
    vehicleType: SoundVehicleType = 'sedan'
  ): void {
    const ctx = this.ctx;
    if (!ctx || !this.engineGain || !this.engineOscMain || !this.engineOscSub || !this.engineFilter) {
      return;
    }

    const now = ctx.currentTime;
    if (!active) {
      if (this.engineActive) {
        this.engineActive = false;
        this.engineGain.gain.setTargetAtTime(0, now, 0.07);
      }
      return;
    }

    this.engineActive = true;
    const absSpeed = Math.max(0, Math.min(220, Math.abs(speedKmh)));
    const absThrottle = Math.max(0, Math.min(1, Math.abs(throttle)));

    // Simulated 4-speed gearbox feel for rich pitch rise + gear drop
    const gearSpan = vehicleType === 'sports' ? 42 : 34;
    const gearIndex = Math.min(3, Math.floor(absSpeed / gearSpan));
    const speedInGear = (absSpeed - gearIndex * gearSpan * 0.72) / gearSpan;
    const rpmNorm = Math.max(0.08, Math.min(1.0, speedInGear * 0.75 + absThrottle * 0.35));

    let baseHz = 44;
    let maxHz = 128;
    if (vehicleType === 'sports') {
      baseHz = 56;
      maxHz = 175;
    } else if (vehicleType === 'police') {
      baseHz = 48;
      maxHz = 148;
    } else if (vehicleType === 'taxi') {
      baseHz = 42;
      maxHz = 122;
    }

    const targetFreq = baseHz + (maxHz - baseHz) * rpmNorm;
    const filterCutoff = 170 + rpmNorm * 720 + absThrottle * 260;
    const targetGain = 0.085 + absThrottle * 0.065 + Math.min(0.05, absSpeed * 0.0005);

    this.engineOscMain.frequency.setTargetAtTime(targetFreq, now, 0.055);
    this.engineOscSub.frequency.setTargetAtTime(targetFreq * 0.5, now, 0.055);
    this.engineFilter.frequency.setTargetAtTime(filterCutoff, now, 0.06);
    this.engineGain.gain.setTargetAtTime(targetGain, now, 0.06);
  }

  public stopEngine(): void {
    this.updateEngine(false, 0, 0);
  }

  /**
   * Update continuous tire screech loop (intensity in 0..1).
   */
  public updateTireScreech(intensity: number): void {
    const ctx = this.ctx;
    if (!ctx || !this.screechGain || !this.screechFilter) return;

    const now = ctx.currentTime;
    const clamped = Math.max(0, Math.min(1, intensity));
    if (clamped < 0.05) {
      this.screechGain.gain.setTargetAtTime(0, now, 0.045);
      return;
    }

    const freq = 1150 + clamped * 520 + Math.sin(now * 23) * 75;
    this.screechFilter.frequency.setTargetAtTime(freq, now, 0.03);
    this.screechGain.gain.setTargetAtTime(clamped * 0.16, now, 0.035);
  }

  /**
   * Update two-tone police pursuit siren loop, attenuated by distance.
   */
  public updatePoliceSiren(active: boolean, distanceMeters = 18): void {
    const ctx = this.ctx;
    if (!ctx || !this.sirenGain || !this.sirenOsc || !this.sirenFilter) return;

    const now = ctx.currentTime;
    const dt = this.lastUpdateTime > 0 ? Math.min(0.1, Math.max(0, now - this.lastUpdateTime)) : 0.016;
    this.lastUpdateTime = now;

    if (!active || distanceMeters > 110) {
      this.sirenGain.gain.setTargetAtTime(0, now, 0.08);
      return;
    }

    this.sirenPhase = (this.sirenPhase + dt * 1.35) % 1;
    // Crisp two-tone police siren (hi-lo alternation with slight portamento)
    const isHigh = this.sirenPhase < 0.5;
    const freq = isHigh ? 880 : 660;

    const distFactor = Math.max(0, 1 - Math.max(0, distanceMeters - 10) / 95);
    const gain = 0.015 + distFactor * distFactor * 0.11;

    this.sirenOsc.frequency.setTargetAtTime(freq, now, 0.018);
    this.sirenFilter.frequency.setTargetAtTime(isHigh ? 1750 : 1350, now, 0.025);
    this.sirenGain.gain.setTargetAtTime(gain, now, 0.06);
  }

  /**
   * Toggle continuous vehicle horn while held.
   */
  public updateHorn(active: boolean): void {
    const ctx = this.ctx;
    if (!ctx || !this.hornGain) return;
    const now = ctx.currentTime;
    this.hornGain.gain.setTargetAtTime(active ? 0.12 : 0, now, 0.02);
  }

  public playHornBurst(durationSec = 0.24): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(0.14, now + 0.015);
    gain.gain.setValueAtTime(0.14, now + Math.max(0.04, durationSec - 0.03));
    gain.gain.exponentialRampToValueAtTime(0.001, now + durationSec);

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 1600;

    const oscA = ctx.createOscillator();
    oscA.type = 'sawtooth';
    oscA.frequency.value = 370;

    const oscB = ctx.createOscillator();
    oscB.type = 'sawtooth';
    oscB.frequency.value = 466.16;

    oscA.connect(filter);
    oscB.connect(filter);
    filter.connect(gain);
    gain.connect(this.compressor);

    oscA.start(now);
    oscB.start(now);
    oscA.stop(now + durationSec + 0.02);
    oscB.stop(now + durationSec + 0.02);
  }

  /**
   * Play synthesized gunshot or melee whoosh for a weapon.
   */
  public playWeaponShot(weaponId: SoundWeaponId): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    switch (weaponId) {
      case 'pistol':
        this.synthPistol(ctx);
        break;
      case 'smg':
        this.synthSmg(ctx);
        break;
      case 'shotgun':
        this.synthShotgun(ctx);
        break;
      case 'fists':
      default:
        this.synthFistSwing(ctx);
        break;
    }
  }

  public playMeleeHit(): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    // Low body thud
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(140, now);
    osc.frequency.exponentialRampToValueAtTime(42, now + 0.11);
    gain.gain.setValueAtTime(0.32, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.13);
    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.14);

    // Dull slap noise
    this.spawnNoiseBurst(ctx, 0.09, 'bandpass', 650, 1.4, 0.2);
  }

  public playWeaponEmpty(): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'square';
    osc.frequency.setValueAtTime(1650, now);
    osc.frequency.exponentialRampToValueAtTime(720, now + 0.022);
    gain.gain.setValueAtTime(0.09, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.028);

    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.032);
  }

  public playWeaponReload(): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    // Mag release click
    this.spawnClick(ctx, now, 1100, 0.08);
    // Mag insert clack
    this.spawnClick(ctx, now + 0.18, 840, 0.1);
    // Slide rack snap
    this.spawnClick(ctx, now + 0.34, 1520, 0.12);
  }

  /**
   * Play collision thud scaled by impact speed (m/s or relative velocity).
   */
  public playCollision(impactSpeed: number): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;
    if (impactSpeed < 2.2) return;

    const intensity = Math.min(1, (impactSpeed - 2.2) / 22);
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(85 + intensity * 45, now);
    osc.frequency.exponentialRampToValueAtTime(28, now + 0.14 + intensity * 0.12);

    gain.gain.setValueAtTime(0.14 + intensity * 0.32, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.16 + intensity * 0.14);

    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.32);

    // Metallic crunch
    this.spawnNoiseBurst(
      ctx,
      0.1 + intensity * 0.14,
      'bandpass',
      700 + intensity * 550,
      1.2,
      0.08 + intensity * 0.24
    );
  }

  /**
   * Play heavy explosion boom + filtered debris noise burst.
   */
  public playExplosion(distanceMeters = 10): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const distScale = Math.max(0.15, 1 - Math.max(0, distanceMeters - 8) / 110);
    const now = ctx.currentTime;

    // Sub-bass shockwave
    const osc = ctx.createOscillator();
    const subGain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(115, now);
    osc.frequency.exponentialRampToValueAtTime(22, now + 0.65);

    subGain.gain.setValueAtTime(0.55 * distScale, now);
    subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.72);

    osc.connect(subGain);
    subGain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.75);

    // Roaring lowpass-swept noise burst
    if (this.noiseBuffer) {
      const src = ctx.createBufferSource();
      src.buffer = this.noiseBuffer;

      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(2400, now);
      filter.frequency.exponentialRampToValueAtTime(130, now + 1.05);

      const shaper = ctx.createWaveShaper();
      if (this.softClipCurve) shaper.curve = this.softClipCurve;

      const nGain = ctx.createGain();
      nGain.gain.setValueAtTime(0.01, now);
      nGain.gain.linearRampToValueAtTime(0.52 * distScale, now + 0.025);
      nGain.gain.exponentialRampToValueAtTime(0.001, now + 1.15);

      src.connect(filter);
      filter.connect(shaper);
      shaper.connect(nGain);
      nGain.connect(this.compressor);
      src.start(now);
      src.stop(now + 1.2);
    }
  }

  /**
   * Play bright chime for cash/health/ammo pickup.
   */
  public playPickup(kind: 'cash' | 'health' | 'armor' | 'ammo' | string = 'cash'): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    const notes =
      kind === 'health'
        ? [523.25, 659.25, 783.99]
        : kind === 'armor'
          ? [440, 587.33, 880]
          : [659.25, 987.77];

    notes.forEach((freq, idx) => {
      const start = now + idx * 0.055;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, start);
      gain.gain.setValueAtTime(0.001, start);
      gain.gain.linearRampToValueAtTime(0.14, start + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.001, start + 0.16);
      osc.connect(gain);
      gain.connect(this.compressor!);
      osc.start(start);
      osc.stop(start + 0.18);
    });
  }

  /**
   * Play dramatic wanted-level escalation or escape sting.
   */
  public playWantedChange(newLevel: number, oldLevel = 0): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    if (newLevel > oldLevel) {
      // Escalation sting: urgent minor/tritone synth pulse
      const freqs = [220, 311.13, 440 + newLevel * 35];
      freqs.forEach((freq, i) => {
        const start = now + i * 0.065;
        const osc = ctx.createOscillator();
        const filter = ctx.createBiquadFilter();
        const gain = ctx.createGain();

        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(freq, start);
        filter.type = 'lowpass';
        filter.frequency.setValueAtTime(1400, start);
        filter.frequency.exponentialRampToValueAtTime(420, start + 0.28);

        gain.gain.setValueAtTime(0.001, start);
        gain.gain.linearRampToValueAtTime(0.12, start + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, start + 0.3);

        osc.connect(filter);
        filter.connect(gain);
        gain.connect(this.compressor!);
        osc.start(start);
        osc.stop(start + 0.32);
      });
    } else if (newLevel === 0 && oldLevel > 0) {
      // Evaded police sting
      const freqs = [587.33, 440, 392];
      freqs.forEach((freq, i) => {
        const start = now + i * 0.075;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(freq, start);
        gain.gain.setValueAtTime(0.11, start);
        gain.gain.exponentialRampToValueAtTime(0.001, start + 0.22);
        osc.connect(gain);
        gain.connect(this.compressor!);
        osc.start(start);
        osc.stop(start + 0.24);
      });
    }
  }

  /**
   * Subtle crisp UI hitmarker feedback when shots land.
   */
  public playHitmarker(isKill = false): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    this.spawnClick(ctx, now, isKill ? 1760 : 1320, 0.075);
    if (isKill) {
      this.spawnClick(ctx, now + 0.045, 980, 0.09);
    }
  }

  /**
   * Short low thud when the player takes damage.
   */
  public playPlayerDamage(): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(120, now);
    osc.frequency.exponentialRampToValueAtTime(38, now + 0.14);
    gain.gain.setValueAtTime(0.28, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.16);
    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(now);
    osc.stop(now + 0.18);
  }

  /**
   * Deep GTA-style dramatic chord on WASTED / game over.
   */
  public playWasted(): void {
    const ctx = this.getReadyContext();
    if (!ctx || !this.compressor) return;

    const now = ctx.currentTime;
    const freqs = [110, 146.83, 164.81];
    freqs.forEach((f) => {
      const osc = ctx.createOscillator();
      const filter = ctx.createBiquadFilter();
      const gain = ctx.createGain();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(f, now);
      osc.frequency.exponentialRampToValueAtTime(f * 0.88, now + 1.2);
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(650, now);
      filter.frequency.exponentialRampToValueAtTime(140, now + 1.25);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.11, now + 0.06);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 1.3);
      osc.connect(filter);
      filter.connect(gain);
      gain.connect(this.compressor!);
      osc.start(now);
      osc.stop(now + 1.35);
    });
  }

  /**
   * Clean up event listeners and audio nodes.
   */
  public dispose(): void {
    this.disposed = true;
    if (typeof window !== 'undefined') {
      window.removeEventListener('pointerdown', this.unlockHandler, { capture: true });
      window.removeEventListener('keydown', this.unlockHandler, { capture: true });
      window.removeEventListener('touchstart', this.unlockHandler, { capture: true });
    }

    try {
      this.engineOscMain?.stop();
      this.engineOscSub?.stop();
      this.screechSource?.stop();
      this.sirenOsc?.stop();
      this.hornOscA?.stop();
      this.hornOscB?.stop();
      void this.ctx?.close();
    } catch {
      // Ignore cleanup errors on already-stopped nodes
    }

    this.ctx = null;
    this.masterGain = null;
    this.compressor = null;
  }

  // ---- Internal synthesis helpers ----

  private getReadyContext(): AudioContext | null {
    if (this.disposed || this.muted) return null;
    if (!this.ctx) return null;
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume().catch(() => {});
      return null;
    }
    return this.ctx.state === 'running' ? this.ctx : null;
  }

  private initContinuousLoops(): void {
    const ctx = this.ctx;
    if (!ctx || !this.compressor) return;

    // 1. Vehicle Engine
    this.engineGain = ctx.createGain();
    this.engineGain.gain.value = 0;

    this.engineFilter = ctx.createBiquadFilter();
    this.engineFilter.type = 'lowpass';
    this.engineFilter.frequency.value = 220;
    this.engineFilter.Q.value = 2.2;

    const engineShaper = ctx.createWaveShaper();
    if (this.softClipCurve) engineShaper.curve = this.softClipCurve;

    this.engineOscMain = ctx.createOscillator();
    this.engineOscMain.type = 'sawtooth';
    this.engineOscMain.frequency.value = 46;

    this.engineOscSub = ctx.createOscillator();
    this.engineOscSub.type = 'triangle';
    this.engineOscSub.frequency.value = 23;

    this.engineOscMain.connect(engineShaper);
    this.engineOscSub.connect(this.engineFilter);
    engineShaper.connect(this.engineFilter);
    this.engineFilter.connect(this.engineGain);
    this.engineGain.connect(this.compressor);

    this.engineOscMain.start();
    this.engineOscSub.start();

    // 2. Tire Screech
    if (this.noiseBuffer) {
      this.screechSource = ctx.createBufferSource();
      this.screechSource.buffer = this.noiseBuffer;
      this.screechSource.loop = true;

      this.screechFilter = ctx.createBiquadFilter();
      this.screechFilter.type = 'bandpass';
      this.screechFilter.frequency.value = 1350;
      this.screechFilter.Q.value = 6.0;

      this.screechGain = ctx.createGain();
      this.screechGain.gain.value = 0;

      this.screechSource.connect(this.screechFilter);
      this.screechFilter.connect(this.screechGain);
      this.screechGain.connect(this.compressor);
      this.screechSource.start();
    }

    // 3. Police Siren
    this.sirenOsc = ctx.createOscillator();
    this.sirenOsc.type = 'sawtooth';
    this.sirenOsc.frequency.value = 720;

    this.sirenFilter = ctx.createBiquadFilter();
    this.sirenFilter.type = 'bandpass';
    this.sirenFilter.frequency.value = 1500;
    this.sirenFilter.Q.value = 1.6;

    this.sirenGain = ctx.createGain();
    this.sirenGain.gain.value = 0;

    this.sirenOsc.connect(this.sirenFilter);
    this.sirenFilter.connect(this.sirenGain);
    this.sirenGain.connect(this.compressor);
    this.sirenOsc.start();

    // 4. Car Horn
    this.hornGain = ctx.createGain();
    this.hornGain.gain.value = 0;
    const hornFilter = ctx.createBiquadFilter();
    hornFilter.type = 'lowpass';
    hornFilter.frequency.value = 1550;

    this.hornOscA = ctx.createOscillator();
    this.hornOscA.type = 'sawtooth';
    this.hornOscA.frequency.value = 370;

    this.hornOscB = ctx.createOscillator();
    this.hornOscB.type = 'sawtooth';
    this.hornOscB.frequency.value = 466.16;

    this.hornOscA.connect(hornFilter);
    this.hornOscB.connect(hornFilter);
    hornFilter.connect(this.hornGain);
    this.hornGain.connect(this.compressor);
    this.hornOscA.start();
    this.hornOscB.start();
  }

  private synthPistol(ctx: AudioContext): void {
    const now = ctx.currentTime;
    // Punchy low-mid body
    const osc = ctx.createOscillator();
    const bodyGain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(210, now);
    osc.frequency.exponentialRampToValueAtTime(52, now + 0.075);
    bodyGain.gain.setValueAtTime(0.36, now);
    bodyGain.gain.exponentialRampToValueAtTime(0.001, now + 0.085);
    osc.connect(bodyGain);
    bodyGain.connect(this.compressor!);
    osc.start(now);
    osc.stop(now + 0.09);

    // Sharp powder crack
    this.spawnSweptNoise(ctx, 0.12, 2600, 420, 0.34);
  }

  private synthSmg(ctx: AudioContext): void {
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const bodyGain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(240, now);
    osc.frequency.exponentialRampToValueAtTime(68, now + 0.05);
    bodyGain.gain.setValueAtTime(0.24, now);
    bodyGain.gain.exponentialRampToValueAtTime(0.001, now + 0.058);
    osc.connect(bodyGain);
    bodyGain.connect(this.compressor!);
    osc.start(now);
    osc.stop(now + 0.062);

    this.spawnSweptNoise(ctx, 0.075, 3200, 680, 0.25);
  }

  private synthShotgun(ctx: AudioContext): void {
    const now = ctx.currentTime;
    // Heavy chest thump
    const osc = ctx.createOscillator();
    const bodyGain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(145, now);
    osc.frequency.exponentialRampToValueAtTime(32, now + 0.19);
    bodyGain.gain.setValueAtTime(0.5, now);
    bodyGain.gain.exponentialRampToValueAtTime(0.001, now + 0.22);
    osc.connect(bodyGain);
    bodyGain.connect(this.compressor!);
    osc.start(now);
    osc.stop(now + 0.23);

    // Wide blast + tail
    this.spawnSweptNoise(ctx, 0.28, 2200, 240, 0.46, true);
  }

  private synthFistSwing(ctx: AudioContext): void {
    this.spawnSweptNoise(ctx, 0.11, 900, 220, 0.15);
  }

  private spawnSweptNoise(
    ctx: AudioContext,
    duration: number,
    startFreq: number,
    endFreq: number,
    peakGain: number,
    saturate = false
  ): void {
    if (!this.noiseBuffer || !this.compressor) return;
    const now = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(startFreq, now);
    filter.frequency.exponentialRampToValueAtTime(Math.max(60, endFreq), now + duration);

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(peakGain, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + duration);

    src.connect(filter);
    if (saturate && this.softClipCurve) {
      const shaper = ctx.createWaveShaper();
      shaper.curve = this.softClipCurve;
      filter.connect(shaper);
      shaper.connect(gain);
    } else {
      filter.connect(gain);
    }

    gain.connect(this.compressor);
    src.start(now);
    src.stop(now + duration + 0.02);
  }

  private spawnNoiseBurst(
    ctx: AudioContext,
    duration: number,
    filterType: BiquadFilterType,
    freq: number,
    q: number,
    peakGain: number
  ): void {
    if (!this.noiseBuffer || !this.compressor) return;
    const now = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;

    const filter = ctx.createBiquadFilter();
    filter.type = filterType;
    filter.frequency.setValueAtTime(freq, now);
    filter.Q.value = q;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(peakGain, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + duration);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(this.compressor);
    src.start(now);
    src.stop(now + duration + 0.02);
  }

  private spawnClick(ctx: AudioContext, startTime: number, freq: number, peakGain: number): void {
    if (!this.compressor) return;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(freq, startTime);
    osc.frequency.exponentialRampToValueAtTime(freq * 0.45, startTime + 0.022);
    gain.gain.setValueAtTime(peakGain, startTime);
    gain.gain.exponentialRampToValueAtTime(0.001, startTime + 0.026);

    osc.connect(gain);
    gain.connect(this.compressor);
    osc.start(startTime);
    osc.stop(startTime + 0.03);
  }

  private createNoiseBuffer(ctx: AudioContext, seconds: number): AudioBuffer {
    const length = Math.floor(ctx.sampleRate * seconds);
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    return buffer;
  }

  private createSoftClipCurve(samples: number): Float32Array<ArrayBuffer> {
    const buffer = new ArrayBuffer(samples * 4);
    const curve = new Float32Array(buffer);
    const k = 3.2;
    for (let i = 0; i < samples; i++) {
      const x = (i * 2) / samples - 1;
      curve[i] = ((1 + k) * x) / (1 + k * Math.abs(x));
    }
    return curve;
  }
}
