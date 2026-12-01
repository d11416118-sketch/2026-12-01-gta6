/// <reference types="vite/client" />
import {
  HudBanner,
  HudState,
  MinimapEntity,
  WEAPON_ORDER,
  WEAPON_SPECS,
  WeaponId,
} from '../types';
import { CityLayout } from '../world/CityLayout';
import './hud.css';

export interface HudOverlayCallbacks {
  onPlayClick?: () => void;
  onResumeClick?: () => void;
  onRestartClick?: () => void;
  onMuteToggle?: () => void;
}

type ModalMode = 'none' | 'start' | 'pause' | 'wasted';

const STAR_SVG = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.2l2.95 6.08 6.7.92-4.88 4.7 1.18 6.66L12 17.36l-5.95 3.2 1.18-6.66-4.88-4.7 6.7-.92z"/></svg>`;

const WEAPON_SVGS: Record<WeaponId, string> = {
  fists: `<svg viewBox="0 0 36 24" aria-hidden="true"><path d="M9 9.5a2.2 2.2 0 0 1 4.4 0v2.5h1V8.2a2.2 2.2 0 0 1 4.4 0V12h1V9a2.1 2.1 0 0 1 4.2 0v4.2h.8a2 2 0 0 1 2 2v2.3c0 3.2-2.6 5.5-6.2 5.5h-5.6c-3.3 0-6-2.2-6-5.7v-7.8z"/></svg>`,
  pistol: `<svg viewBox="0 0 36 24" aria-hidden="true"><path d="M4 7h24v4h-6l-1.5 3H14l-2.8 7H6.5l2.2-7H6V9H4V7zm24 1.2h3v2.3h-3V8.2z"/></svg>`,
  smg: `<svg viewBox="0 0 36 24" aria-hidden="true"><path d="M3 8h22v4.5h-4.5v5.5h-3.2v-5.5H13l-2.4 6.5H6.8l2-6.5H5.5V11H3V8zm22 1h8v2.2h-8V9zM11 5.5h6V8h-6V5.5z"/></svg>`,
  shotgun: `<svg viewBox="0 0 36 24" aria-hidden="true"><path d="M2 10.5l6.5-1.5H33v2.5H20.5l-1.5 2H11l-5 5H2.5l3.8-4.8L2 12.8v-2.3zm11 3.5h6.5v1.6H13V14z"/></svg>`,
};

const SLOT_LABELS: Record<WeaponId, string> = {
  fists: '1 拳',
  pistol: '2 槍',
  smg: '3 衝',
  shotgun: '4 霰',
};

const MINIMAP_EXTENT = 105; // covers [-105, 105] world meters (210m x 210m)
const MINIMAP_TEX_PX_PER_M = 4;
const MINIMAP_SIZE_CSS = 188;
const MINIMAP_ZOOM_PX_PER_M = 1.95;

export class HudOverlay {
  private readonly container: HTMLElement;
  private readonly layout: CityLayout;
  private callbacks: HudOverlayCallbacks;

  private readonly rootEl: HTMLDivElement;
  private readonly muteBtn: HTMLButtonElement;
  private readonly killsPill: HTMLSpanElement;

  private readonly wantedRow: HTMLDivElement;
  private readonly starEls: HTMLSpanElement[] = [];
  private readonly cashEl: HTMLDivElement;
  private readonly healthFill: HTMLDivElement;
  private readonly healthVal: HTMLSpanElement;
  private readonly armorFill: HTMLDivElement;
  private readonly armorVal: HTMLSpanElement;

  private readonly weaponIconEl: HTMLDivElement;
  private readonly weaponNameEl: HTMLDivElement;
  private readonly weaponAmmoEl: HTMLDivElement;
  private readonly reloadTrackEl: HTMLDivElement;
  private readonly reloadFillEl: HTMLDivElement;
  private readonly slotChips: Map<WeaponId, HTMLSpanElement> = new Map();

  private readonly minimapWrapEl: HTMLDivElement;
  private readonly minimapCanvas: HTMLCanvasElement;
  private readonly minimapCtx: CanvasRenderingContext2D;
  private readonly minimapNorthEl: HTMLDivElement;
  private readonly staticMapCanvas: HTMLCanvasElement;

  private readonly vehiclePanel: HTMLDivElement;
  private readonly vehNameEl: HTMLDivElement;
  private readonly vehSirenBadge: HTMLSpanElement;
  private readonly vehSpeedEl: HTMLSpanElement;
  private readonly vehHpFill: HTMLDivElement;

  private readonly crosshairEl: HTMLDivElement;
  private readonly hitmarkerEl: HTMLDivElement;
  private readonly chReloadEl: HTMLDivElement;
  private readonly chReloadFillEl: HTMLDivElement;

  private readonly promptEl: HTMLDivElement;
  private readonly toastEl: HTMLDivElement;
  private readonly damageVignetteEl: HTMLDivElement;

  private readonly overlayEl: HTMLDivElement;
  private readonly modalBadgeEl: HTMLDivElement;
  private readonly modalTitleEl: HTMLHeadingElement;
  private readonly modalSubtitleEl: HTMLParagraphElement;
  private readonly controlsGridEl: HTMLDivElement;
  private readonly wastedStatsEl: HTMLDivElement;
  private readonly statCashEl: HTMLSpanElement;
  private readonly statKillsEl: HTMLSpanElement;
  private readonly statHijackEl: HTMLSpanElement;
  private readonly statWantedEl: HTMLSpanElement;
  private readonly primaryBtn: HTMLButtonElement;
  private readonly secondaryBtn: HTMLButtonElement;

  private currentModalMode: ModalMode = 'none';
  private activeWeaponCached: WeaponId | null = null;
  private lastHealth = 100;

  private toastTimer = 0;
  private hitmarkerTimer = 0;
  private fireRecoilTimer = 0;
  private damageFlashTimer = 0;
  private lastTimestampMs = 0;

  constructor(
    container: HTMLElement,
    layout: CityLayout,
    callbacks: HudOverlayCallbacks = {},
  ) {
    this.container = container;
    this.layout = layout;
    this.callbacks = callbacks;

    this.rootEl = document.createElement('div');
    this.rootEl.className = 'hud-root';

    // ---- Top-Left Utility Pills ----
    const topLeft = document.createElement('div');
    topLeft.className = 'hud-top-left';

    this.muteBtn = document.createElement('button');
    this.muteBtn.type = 'button';
    this.muteBtn.tabIndex = -1;
    this.muteBtn.className = 'hud-pill hud-mute-btn';
    this.muteBtn.textContent = '🔊 音效 [M]';
    this.muteBtn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
    });
    this.muteBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.muteBtn.blur();
      this.callbacks.onMuteToggle?.();
    });

    this.killsPill = document.createElement('span');
    this.killsPill.className = 'hud-pill';
    this.killsPill.textContent = '擊倒 0';

    topLeft.append(this.muteBtn, this.killsPill);

    // ---- Top-Right GTA Cluster ----
    const topRight = document.createElement('div');
    topRight.className = 'hud-top-right';

    this.wantedRow = document.createElement('div');
    this.wantedRow.className = 'hud-wanted-row';
    for (let i = 0; i < 5; i++) {
      const star = document.createElement('span');
      star.className = 'hud-star';
      star.innerHTML = STAR_SVG;
      this.starEls.push(star);
      this.wantedRow.appendChild(star);
    }

    this.cashEl = document.createElement('div');
    this.cashEl.className = 'hud-cash';
    this.cashEl.textContent = '$0';

    const vitals = document.createElement('div');
    vitals.className = 'hud-vitals';

    const hpRow = this.createVitalRow('HP', 'is-health');
    this.healthFill = hpRow.fill;
    this.healthVal = hpRow.val;

    const apRow = this.createVitalRow('AP', 'is-armor');
    this.armorFill = apRow.fill;
    this.armorVal = apRow.val;

    vitals.append(hpRow.row, apRow.row);

    const weaponCard = document.createElement('div');
    weaponCard.className = 'hud-weapon-card';

    this.weaponIconEl = document.createElement('div');
    this.weaponIconEl.className = 'hud-weapon-icon';

    const weaponMeta = document.createElement('div');
    weaponMeta.className = 'hud-weapon-meta';

    this.weaponNameEl = document.createElement('div');
    this.weaponNameEl.className = 'hud-weapon-name';

    this.weaponAmmoEl = document.createElement('div');
    this.weaponAmmoEl.className = 'hud-weapon-ammo';

    this.reloadTrackEl = document.createElement('div');
    this.reloadTrackEl.className = 'hud-reload-track';
    this.reloadFillEl = document.createElement('div');
    this.reloadFillEl.className = 'hud-reload-fill';
    this.reloadTrackEl.appendChild(this.reloadFillEl);

    const slotsRow = document.createElement('div');
    slotsRow.className = 'hud-weapon-slots';
    for (const id of WEAPON_ORDER) {
      const chip = document.createElement('span');
      chip.className = 'hud-slot-chip';
      chip.textContent = SLOT_LABELS[id];
      this.slotChips.set(id, chip);
      slotsRow.appendChild(chip);
    }

    weaponMeta.append(this.weaponNameEl, this.weaponAmmoEl, this.reloadTrackEl, slotsRow);
    weaponCard.append(this.weaponIconEl, weaponMeta);

    topRight.append(this.wantedRow, this.cashEl, vitals, weaponCard);

    // ---- Bottom-Left Minimap ----
    this.minimapWrapEl = document.createElement('div');
    this.minimapWrapEl.className = 'hud-minimap-wrap';

    const minimapInner = document.createElement('div');
    minimapInner.className = 'hud-minimap-inner';

    this.minimapCanvas = document.createElement('canvas');
    this.minimapCanvas.className = 'hud-minimap-canvas';
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.minimapCanvas.width = Math.round(MINIMAP_SIZE_CSS * dpr);
    this.minimapCanvas.height = Math.round(MINIMAP_SIZE_CSS * dpr);
    const ctx = this.minimapCanvas.getContext('2d');
    if (!ctx) {
      throw new Error('Failed to create 2D context for minimap canvas');
    }
    this.minimapCtx = ctx;
    this.minimapCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const minimapFrame = document.createElement('div');
    minimapFrame.className = 'hud-minimap-frame';

    this.minimapNorthEl = document.createElement('div');
    this.minimapNorthEl.className = 'hud-minimap-north';
    this.minimapNorthEl.textContent = 'N';

    const minimapLabel = document.createElement('div');
    minimapLabel.className = 'hud-minimap-label';
    minimapLabel.textContent = '箱庭市 RADAR';

    minimapInner.append(this.minimapCanvas, minimapFrame, this.minimapNorthEl, minimapLabel);
    this.minimapWrapEl.appendChild(minimapInner);

    this.staticMapCanvas = this.bakeStaticCityMap();

    // ---- Bottom-Right Vehicle Panel ----
    this.vehiclePanel = document.createElement('div');
    this.vehiclePanel.className = 'hud-vehicle-panel is-hidden';

    const vehHeader = document.createElement('div');
    vehHeader.className = 'hud-veh-header';
    this.vehNameEl = document.createElement('div');
    this.vehNameEl.className = 'hud-veh-name';
    this.vehSirenBadge = document.createElement('span');
    this.vehSirenBadge.className = 'hud-siren-badge';
    this.vehSirenBadge.textContent = 'SIREN';
    vehHeader.append(this.vehNameEl, this.vehSirenBadge);

    const vehSpeedRow = document.createElement('div');
    vehSpeedRow.className = 'hud-veh-speed-row';
    this.vehSpeedEl = document.createElement('span');
    this.vehSpeedEl.className = 'hud-veh-speed';
    this.vehSpeedEl.textContent = '0';
    const vehUnit = document.createElement('span');
    vehUnit.className = 'hud-veh-unit';
    vehUnit.textContent = 'KM/H';
    vehSpeedRow.append(this.vehSpeedEl, vehUnit);

    const vehHpTrack = document.createElement('div');
    vehHpTrack.className = 'hud-veh-hp-track';
    this.vehHpFill = document.createElement('div');
    this.vehHpFill.className = 'hud-veh-hp-fill';
    vehHpTrack.appendChild(this.vehHpFill);

    const vehHints = document.createElement('div');
    vehHints.className = 'hud-veh-hints';
    vehHints.innerHTML = '<span>[Space] 甩尾手煞</span><span>[F] 下車</span>';

    this.vehiclePanel.append(vehHeader, vehSpeedRow, vehHpTrack, vehHints);

    // ---- Center Crosshair & Hitmarker ----
    this.crosshairEl = document.createElement('div');
    this.crosshairEl.className = 'hud-crosshair';
    this.crosshairEl.innerHTML = `
      <span class="hud-ch-dot"></span>
      <span class="hud-ch-tick top"></span>
      <span class="hud-ch-tick bottom"></span>
      <span class="hud-ch-tick left"></span>
      <span class="hud-ch-tick right"></span>
    `;

    this.hitmarkerEl = document.createElement('div');
    this.hitmarkerEl.className = 'hud-hitmarker';
    this.hitmarkerEl.innerHTML = '<span></span><span></span><span></span><span></span>';

    this.chReloadEl = document.createElement('div');
    this.chReloadEl.className = 'hud-ch-reload';
    this.chReloadFillEl = document.createElement('div');
    this.chReloadFillEl.className = 'hud-ch-reload-fill';
    this.chReloadEl.appendChild(this.chReloadFillEl);

    // ---- Prompt, Toast, Vignette ----
    this.promptEl = document.createElement('div');
    this.promptEl.className = 'hud-prompt';

    this.toastEl = document.createElement('div');
    this.toastEl.className = 'hud-toast';

    this.damageVignetteEl = document.createElement('div');
    this.damageVignetteEl.className = 'hud-damage-vignette';

    // ---- Start / Pause / Wasted Modal Overlay ----
    this.overlayEl = document.createElement('div');
    this.overlayEl.className = 'hud-overlay';

    const modal = document.createElement('div');
    modal.className = 'hud-modal';

    this.modalBadgeEl = document.createElement('div');
    this.modalBadgeEl.className = 'hud-modal-badge';

    this.modalTitleEl = document.createElement('h1');
    this.modalTitleEl.className = 'hud-modal-title';

    this.modalSubtitleEl = document.createElement('p');
    this.modalSubtitleEl.className = 'hud-modal-subtitle';

    this.controlsGridEl = document.createElement('div');
    this.controlsGridEl.className = 'hud-controls-grid';
    this.controlsGridEl.innerHTML = `
      <div class="hud-ctrl-item"><span>移動 / 駕駛車輛</span><span class="hud-keycap">WASD</span></div>
      <div class="hud-ctrl-item"><span>衝刺奔跑</span><span class="hud-keycap">Shift</span></div>
      <div class="hud-ctrl-item"><span>跳躍 / 甩尾手煞</span><span class="hud-keycap">Space</span></div>
      <div class="hud-ctrl-item"><span>滑鼠瞄準視角</span><span class="hud-keycap">Mouse</span></div>
      <div class="hud-ctrl-item"><span>射擊 / 近戰攻擊</span><span class="hud-keycap">左鍵</span></div>
      <div class="hud-ctrl-item"><span>精準瞄準 (OTS)</span><span class="hud-keycap">右鍵</span></div>
      <div class="hud-ctrl-item"><span>切換武器</span><span class="hud-keycap">1 - 4</span></div>
      <div class="hud-ctrl-item"><span>更換彈匣</span><span class="hud-keycap">R</span></div>
      <div class="hud-ctrl-item"><span>上下車 / 搶車</span><span class="hud-keycap">F</span></div>
      <div class="hud-ctrl-item"><span>音效靜音切換</span><span class="hud-keycap">M</span></div>
      <div class="hud-ctrl-item"><span>暫停選單</span><span class="hud-keycap">P / Esc</span></div>
    `;

    this.wastedStatsEl = document.createElement('div');
    this.wastedStatsEl.className = 'hud-wasted-stats';
    this.wastedStatsEl.style.display = 'none';

    const sCash = this.createStatBox('現金');
    const sKills = this.createStatBox('擊倒目標');
    const sHijack = this.createStatBox('搶車次數');
    const sWanted = this.createStatBox('最高通緝');
    this.statCashEl = sCash.val;
    this.statKillsEl = sKills.val;
    this.statHijackEl = sHijack.val;
    this.statWantedEl = sWanted.val;
    this.wastedStatsEl.append(sCash.box, sKills.box, sHijack.box, sWanted.box);

    const btnRow = document.createElement('div');
    btnRow.className = 'hud-btn-row';

    this.primaryBtn = document.createElement('button');
    this.primaryBtn.type = 'button';
    this.primaryBtn.className = 'hud-primary-btn';
    this.primaryBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.primaryBtn.blur();
      this.handlePrimaryModalAction();
    });

    this.secondaryBtn = document.createElement('button');
    this.secondaryBtn.type = 'button';
    this.secondaryBtn.className = 'hud-primary-btn is-danger';
    this.secondaryBtn.textContent = '重新開始';
    this.secondaryBtn.style.display = 'none';
    this.secondaryBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (this.currentModalMode !== 'pause') return;
      this.secondaryBtn.blur();
      this.callbacks.onRestartClick?.();
      this.tryRequestPointerLock();
    });

    btnRow.append(this.primaryBtn, this.secondaryBtn);

    modal.append(
      this.modalBadgeEl,
      this.modalTitleEl,
      this.modalSubtitleEl,
      this.controlsGridEl,
      this.wastedStatsEl,
      btnRow,
    );
    this.overlayEl.appendChild(modal);

    // Mount everything into #app
    this.rootEl.append(
      this.damageVignetteEl,
      topLeft,
      topRight,
      this.minimapWrapEl,
      this.vehiclePanel,
      this.crosshairEl,
      this.hitmarkerEl,
      this.chReloadEl,
      this.promptEl,
      this.toastEl,
      this.overlayEl,
    );
    this.container.appendChild(this.rootEl);

    this.applyWeaponDisplay('fists');
    this.setModalMode('start');
  }

  public setCallbacks(callbacks: HudOverlayCallbacks): void {
    this.callbacks = callbacks;
  }

  /**
   * Update all HUD panels, minimap radar, crosshair, and overlays from game state.
   */
  public update(state: HudState, dtSec?: number): void {
    const nowMs = performance.now();
    const dt =
      dtSec !== undefined
        ? Math.max(0, Math.min(0.25, dtSec))
        : this.lastTimestampMs > 0
          ? Math.max(0, Math.min(0.25, (nowMs - this.lastTimestampMs) / 1000))
          : 0.016;
    this.lastTimestampMs = nowMs;

    this.tickTimers(dt);

    // 1. Top-left utility pills
    this.muteBtn.textContent = state.soundMuted ? '🔇 已靜音 [M]' : '🔊 音效 [M]';
    this.muteBtn.classList.toggle('is-muted', state.soundMuted);
    this.killsPill.textContent = `擊倒 ${state.kills}`;

    // 2. Wanted stars & radar alert border
    const stars = Math.max(0, Math.min(5, Math.round(state.wantedLevel)));
    this.starEls.forEach((el, idx) => {
      el.classList.toggle('is-active', idx < stars);
    });
    const isChasing = stars > 0 && !state.wantedFlashing;
    const isCooldown = stars > 0 && state.wantedFlashing;
    this.wantedRow.classList.toggle('is-chasing', isChasing);
    this.wantedRow.classList.toggle('is-cooldown', isCooldown);
    this.minimapWrapEl.classList.toggle('is-wanted-chasing', isChasing);
    this.minimapWrapEl.classList.toggle('is-wanted-cooldown', isCooldown);

    // 3. Cash, Health & Armor
    this.cashEl.textContent = `$${Math.max(0, Math.floor(state.cash)).toLocaleString('en-US')}`;

    const maxHp = Math.max(1, state.maxHealth);
    const hpPct = Math.max(0, Math.min(100, (state.health / maxHp) * 100));
    this.healthFill.style.width = `${hpPct.toFixed(1)}%`;
    this.healthFill.classList.toggle('is-low', hpPct <= 30);
    this.healthVal.textContent = `${Math.max(0, Math.ceil(state.health))}`;

    if (state.health < this.lastHealth - 0.5 && state.started && !state.gameOver) {
      this.triggerDamageFlash();
    }
    this.lastHealth = state.health;

    const maxAp = Math.max(1, state.maxArmor);
    const apPct = Math.max(0, Math.min(100, (state.armor / maxAp) * 100));
    this.armorFill.style.width = `${apPct.toFixed(1)}%`;
    this.armorVal.textContent = `${Math.max(0, Math.ceil(state.armor))}`;

    const lowHealthPersistent = state.started && !state.gameOver && hpPct > 0 && hpPct <= 22;
    this.damageVignetteEl.classList.toggle(
      'is-visible',
      this.damageFlashTimer > 0 || lowHealthPersistent,
    );

    // 4. Weapon & Ammo
    if (this.activeWeaponCached !== state.activeWeapon) {
      this.applyWeaponDisplay(state.activeWeapon);
    }

    if (state.activeWeapon === 'fists') {
      this.weaponAmmoEl.innerHTML = '<span>∞</span><span class="ammo-reserve">近戰</span>';
    } else if (state.isReloading) {
      const pct = Math.max(0, Math.min(100, Math.round(state.reloadProgress * 100)));
      this.weaponAmmoEl.innerHTML = `<span>換彈中</span><span class="ammo-reserve">${pct}%</span>`;
    } else {
      this.weaponAmmoEl.innerHTML = `<span>${state.ammoInMag}</span><span class="ammo-reserve">/ ${state.ammoReserve}</span>`;
    }

    const reloadPct = Math.max(0, Math.min(100, state.reloadProgress * 100));
    this.reloadTrackEl.classList.toggle('is-visible', state.isReloading);
    this.reloadFillEl.style.width = `${reloadPct.toFixed(1)}%`;
    this.chReloadEl.classList.toggle('is-visible', state.isReloading && !state.inVehicle);
    this.chReloadFillEl.style.width = `${reloadPct.toFixed(1)}%`;

    // 5. Vehicle Speedometer
    this.vehiclePanel.classList.toggle('is-hidden', !state.inVehicle || !state.started || state.gameOver);
    if (state.inVehicle) {
      this.vehNameEl.textContent = state.vehicleName || '載具';
      this.vehSirenBadge.classList.toggle('is-active', state.vehicleSirenActive);
      this.vehSpeedEl.textContent = `${Math.round(Math.abs(state.vehicleSpeedKmh))}`;
      const vMaxHp = Math.max(1, state.vehicleMaxHealth);
      const vHpPct = Math.max(0, Math.min(100, (state.vehicleHealth / vMaxHp) * 100));
      this.vehHpFill.style.width = `${vHpPct.toFixed(1)}%`;
      this.vehHpFill.classList.toggle('is-damaged', vHpPct <= 55 && vHpPct > 28);
      this.vehHpFill.classList.toggle('is-critical', vHpPct <= 28);
    }

    // 6. Crosshair
    const hideCrosshair = !state.started || state.paused || state.gameOver || state.inVehicle;
    this.crosshairEl.classList.toggle('is-hidden', hideCrosshair);
    this.crosshairEl.classList.toggle('is-aiming', state.isAiming);
    this.crosshairEl.classList.toggle('is-firing', this.fireRecoilTimer > 0);
    const spreadGap = state.isAiming
      ? Math.max(3, Math.min(16, 4 + state.crosshairSpread * 130))
      : Math.max(6, Math.min(24, 7 + state.crosshairSpread * 175));
    const finalGap = spreadGap + (this.fireRecoilTimer > 0 ? 5 : 0);
    this.crosshairEl.style.setProperty('--ch-gap', `${finalGap.toFixed(1)}px`);

    // 7. Interaction Prompt
    const showPrompt =
      Boolean(state.promptText) && state.started && !state.paused && !state.gameOver;
    if (showPrompt && state.promptText) {
      this.promptEl.textContent = state.promptText;
    }
    this.promptEl.classList.toggle('is-visible', showPrompt);

    // 8. Modal Overlay Mode
    let targetMode: ModalMode = 'none';
    if (!state.started) {
      targetMode = 'start';
    } else if (state.gameOver) {
      targetMode = 'wasted';
    } else if (state.paused) {
      targetMode = 'pause';
    }
    if (targetMode !== this.currentModalMode) {
      this.setModalMode(targetMode);
    }
    if (targetMode === 'wasted') {
      this.statCashEl.textContent = `$${Math.floor(state.cash).toLocaleString('en-US')}`;
      this.statKillsEl.textContent = `${state.stats.kills}`;
      this.statHijackEl.textContent = `${state.stats.carsHijacked}`;
      this.statWantedEl.textContent = `${state.stats.maxWantedReached} ★`;
    }

    // 9. Minimap Radar
    this.renderMinimap(state, nowMs);
  }

  /**
   * Show a brief top-center GTA toast banner (e.g. "通緝等級提升 ★", "WASTED").
   */
  public showBanner(banner: HudBanner | string, durationSec?: number): void {
    const payload: HudBanner = typeof banner === 'string' ? { text: banner } : banner;
    const tone = payload.tone ?? 'info';
    const dur = durationSec ?? payload.duration ?? 2.4;

    this.toastEl.textContent = payload.text;
    this.toastEl.className = `hud-toast is-visible is-${tone}`;
    this.toastTimer = Math.max(0.4, dur);
  }

  /**
   * Flash hitmarker X over center crosshair when a shot hits an NPC or vehicle.
   */
  public triggerHitmarker(isKill = false): void {
    this.hitmarkerTimer = isKill ? 0.19 : 0.12;
    this.hitmarkerEl.classList.add('is-visible');
    this.hitmarkerEl.classList.toggle('is-kill', isKill);
  }

  /**
   * Expand crosshair momentarily on weapon discharge.
   */
  public triggerFireRecoil(): void {
    this.fireRecoilTimer = 0.09;
  }

  /**
   * Pulse red edge vignette when player receives damage.
   */
  public triggerDamageFlash(): void {
    this.damageFlashTimer = 0.28;
    this.damageVignetteEl.classList.add('is-visible');
  }

  public dispose(): void {
    this.rootEl.remove();
  }

  // ---- Internal helpers ----

  private createVitalRow(
    label: string,
    fillClass: string,
  ): { row: HTMLDivElement; fill: HTMLDivElement; val: HTMLSpanElement } {
    const row = document.createElement('div');
    row.className = 'hud-bar-row';

    const lbl = document.createElement('span');
    lbl.className = 'hud-bar-label';
    lbl.textContent = label;

    const track = document.createElement('div');
    track.className = 'hud-bar-track';

    const fill = document.createElement('div');
    fill.className = `hud-bar-fill ${fillClass}`;
    track.appendChild(fill);

    const val = document.createElement('span');
    val.className = 'hud-bar-val';
    val.textContent = '100';

    row.append(lbl, track, val);
    return { row, fill, val };
  }

  private createStatBox(label: string): { box: HTMLDivElement; val: HTMLSpanElement } {
    const box = document.createElement('div');
    box.className = 'hud-stat-box';
    const lbl = document.createElement('span');
    lbl.className = 'hud-stat-label';
    lbl.textContent = label;
    const val = document.createElement('span');
    val.className = 'hud-stat-value';
    val.textContent = '0';
    box.append(lbl, val);
    return { box, val };
  }

  private applyWeaponDisplay(weaponId: WeaponId): void {
    this.activeWeaponCached = weaponId;
    const spec = WEAPON_SPECS[weaponId];
    this.weaponIconEl.innerHTML = WEAPON_SVGS[weaponId];
    this.weaponNameEl.textContent = `${spec.labelZh} ${spec.name}`;

    for (const [id, chip] of this.slotChips.entries()) {
      chip.classList.toggle('is-active', id === weaponId);
    }
  }

  private setModalMode(mode: ModalMode): void {
    this.currentModalMode = mode;
    this.overlayEl.dataset.modalMode = mode;
    this.overlayEl.inert = mode === 'none';
    if (mode === 'none') {
      this.overlayEl.classList.add('is-hidden');
      if (
        document.activeElement instanceof HTMLElement &&
        this.rootEl.contains(document.activeElement)
      ) {
        document.activeElement.blur();
      }
      return;
    }

    this.overlayEl.classList.remove('is-hidden');
    if (mode === 'start') {
      this.modalBadgeEl.textContent = '3D MINIATURE CITY SANDBOX';
      this.modalTitleEl.className = 'hud-modal-title';
      this.modalTitleEl.textContent = '箱庭世界';
      this.modalSubtitleEl.textContent =
        '自由探索、駕駛載具、街頭駁火與警方追緝的迷你開放都市沙盒';
      this.controlsGridEl.style.display = 'grid';
      this.wastedStatsEl.style.display = 'none';
      this.primaryBtn.className = 'hud-primary-btn';
      this.primaryBtn.textContent = '開始遊戲 (點擊鎖定滑鼠)';
      this.secondaryBtn.style.display = 'none';
    } else if (mode === 'pause') {
      this.modalBadgeEl.textContent = 'GAME PAUSED';
      this.modalTitleEl.className = 'hud-modal-title';
      this.modalTitleEl.textContent = '遊戲暫停';
      this.modalSubtitleEl.textContent = '點擊繼續遊戲即可恢復滑鼠瞄準控制';
      this.controlsGridEl.style.display = 'grid';
      this.wastedStatsEl.style.display = 'none';
      this.primaryBtn.className = 'hud-primary-btn';
      this.primaryBtn.textContent = '繼續遊戲';
      this.secondaryBtn.style.display = 'inline-block';
    } else if (mode === 'wasted') {
      this.modalBadgeEl.textContent = 'CRITICAL INJURY';
      this.modalTitleEl.className = 'hud-modal-title is-wasted';
      this.modalTitleEl.textContent = 'WASTED / 重傷倒地';
      this.modalSubtitleEl.textContent = '你在街頭行動中倒下了，點擊下方按鈕重返都市。';
      this.controlsGridEl.style.display = 'none';
      this.wastedStatsEl.style.display = 'flex';
      this.primaryBtn.className = 'hud-primary-btn is-danger';
      this.primaryBtn.textContent = '重新開始';
      this.secondaryBtn.style.display = 'none';
    }
  }

  private handlePrimaryModalAction(): void {
    if (this.currentModalMode === 'none') return;
    if (this.currentModalMode === 'start') {
      this.callbacks.onPlayClick?.();
      this.tryRequestPointerLock();
    } else if (this.currentModalMode === 'pause') {
      this.callbacks.onResumeClick?.();
      this.tryRequestPointerLock();
    } else if (this.currentModalMode === 'wasted') {
      this.callbacks.onRestartClick?.();
      this.tryRequestPointerLock();
    }
  }

  private tryRequestPointerLock(): void {
    const canvas =
      this.container.querySelector('canvas.game-canvas') ??
      document.querySelector('canvas.game-canvas');
    if (canvas && document.pointerLockElement !== canvas) {
      try {
        const res = (canvas as HTMLElement).requestPointerLock?.() as unknown;
        if (res && typeof (res as Promise<void>).catch === 'function') {
          (res as Promise<void>).catch(() => {});
        }
      } catch {
        // Fallback look mode remains functional if pointer lock is blocked
      }
    }
  }

  private tickTimers(dt: number): void {
    if (this.toastTimer > 0) {
      this.toastTimer -= dt;
      if (this.toastTimer <= 0) {
        this.toastTimer = 0;
        this.toastEl.classList.remove('is-visible');
      }
    }

    if (this.hitmarkerTimer > 0) {
      this.hitmarkerTimer -= dt;
      if (this.hitmarkerTimer <= 0) {
        this.hitmarkerTimer = 0;
        this.hitmarkerEl.classList.remove('is-visible', 'is-kill');
      }
    }

    if (this.fireRecoilTimer > 0) {
      this.fireRecoilTimer = Math.max(0, this.fireRecoilTimer - dt);
    }

    if (this.damageFlashTimer > 0) {
      this.damageFlashTimer = Math.max(0, this.damageFlashTimer - dt);
    }
  }

  // ---- Live 2D Minimap Radar ----

  private bakeStaticCityMap(): HTMLCanvasElement {
    const sizePx = Math.round(MINIMAP_EXTENT * 2 * MINIMAP_TEX_PX_PER_M);
    const canvas = document.createElement('canvas');
    canvas.width = sizePx;
    canvas.height = sizePx;
    const ctx = canvas.getContext('2d');
    if (!ctx) return canvas;

    const toPx = (worldCoord: number) => (worldCoord + MINIMAP_EXTENT) * MINIMAP_TEX_PX_PER_M;
    const scaleLen = (meters: number) => meters * MINIMAP_TEX_PX_PER_M;

    // 1. Base terrain
    ctx.fillStyle = '#151c28';
    ctx.fillRect(0, 0, sizePx, sizePx);

    // 2. Outer sidewalk promenade
    ctx.fillStyle = '#2a3547';
    for (const r of this.layout.outerSidewalkRects) {
      ctx.fillRect(
        toPx(r.minX),
        toPx(r.minZ),
        scaleLen(r.maxX - r.minX),
        scaleLen(r.maxZ - r.minZ),
      );
    }

    // 3. City blocks (sidewalk + park)
    for (const block of this.layout.blocks) {
      const sr = block.sidewalkRect;
      ctx.fillStyle = '#2d394c';
      ctx.fillRect(
        toPx(sr.minX),
        toPx(sr.minZ),
        scaleLen(sr.maxX - sr.minX),
        scaleLen(sr.maxZ - sr.minZ),
      );

      if (block.district === 'park') {
        const ir = block.innerRect;
        ctx.fillStyle = '#1e5b3a';
        ctx.fillRect(
          toPx(ir.minX),
          toPx(ir.minZ),
          scaleLen(ir.maxX - ir.minX),
          scaleLen(ir.maxZ - ir.minZ),
        );

        // Park walking paths
        const midX = toPx((ir.minX + ir.maxX) * 0.5);
        const midZ = toPx((ir.minZ + ir.maxZ) * 0.5);
        ctx.strokeStyle = '#3b4a5e';
        ctx.lineWidth = scaleLen(2.2);
        ctx.beginPath();
        ctx.moveTo(toPx(ir.minX), midZ);
        ctx.lineTo(toPx(ir.maxX), midZ);
        ctx.moveTo(midX, toPx(ir.minZ));
        ctx.lineTo(midX, toPx(ir.maxZ));
        ctx.stroke();

        // Central fountain pool
        const fp = this.layout.park.fountainPos;
        ctx.fillStyle = '#38bdf8';
        ctx.beginPath();
        ctx.arc(
          toPx(fp.x),
          toPx(fp.z),
          scaleLen(this.layout.park.fountainRadius),
          0,
          Math.PI * 2,
        );
        ctx.fill();
      }
    }

    // 4. Asphalt roads + center lane lines
    for (const road of this.layout.roads) {
      const rr = road.rect;
      ctx.fillStyle = '#0e131b';
      ctx.fillRect(
        toPx(rr.minX),
        toPx(rr.minZ),
        scaleLen(rr.maxX - rr.minX),
        scaleLen(rr.maxZ - rr.minZ),
      );

      ctx.strokeStyle = 'rgba(250, 204, 21, 0.35)';
      ctx.lineWidth = Math.max(1, scaleLen(0.28));
      ctx.setLineDash([scaleLen(2.2), scaleLen(2.0)]);
      ctx.beginPath();
      if (road.axis === 'NS') {
        ctx.moveTo(toPx(road.centerCoord), toPx(road.start));
        ctx.lineTo(toPx(road.centerCoord), toPx(road.end));
      } else {
        ctx.moveTo(toPx(road.start), toPx(road.centerCoord));
        ctx.lineTo(toPx(road.end), toPx(road.centerCoord));
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 5. Buildings with crisp rooftops
    for (const b of this.layout.buildings) {
      const br = b.rect;
      const bx = toPx(br.minX);
      const bz = toPx(br.minZ);
      const bw = scaleLen(br.maxX - br.minX);
      const bh = scaleLen(br.maxZ - br.minZ);

      ctx.fillStyle = 'rgba(0, 0, 0, 0.35)';
      ctx.fillRect(bx + 3, bz + 3, bw, bh);

      ctx.fillStyle = b.isOuterRim ? '#334155' : '#475569';
      ctx.fillRect(bx, bz, bw, bh);

      ctx.strokeStyle = '#1e293b';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(bx, bz, bw, bh);
    }

    return canvas;
  }

  private renderMinimap(state: HudState, nowMs: number): void {
    const ctx = this.minimapCtx;
    const size = MINIMAP_SIZE_CSS;
    const cx = size * 0.5;
    const cy = size * 0.5;

    const px = state.playerPos.x;
    const pz = state.playerPos.z;
    const camYaw = Number.isFinite(state.cameraYaw) ? state.cameraYaw : state.playerYaw;
    const playerYaw = Number.isFinite(state.playerYaw) ? state.playerYaw : camYaw;

    // Canvas rotation so cameraYaw forward points straight UP on radar
    const mapRotation = camYaw - Math.PI;
    const flashBlue = Math.floor(nowMs / 240) % 2 === 0;

    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#0f1520';
    ctx.fillRect(0, 0, size, size);

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(mapRotation);
    ctx.scale(MINIMAP_ZOOM_PX_PER_M, MINIMAP_ZOOM_PX_PER_M);

    // Draw pre-baked static city map centered at player's world coordinates
    ctx.drawImage(
      this.staticMapCanvas,
      -MINIMAP_EXTENT - px,
      -MINIMAP_EXTENT - pz,
      MINIMAP_EXTENT * 2,
      MINIMAP_EXTENT * 2,
    );

    // Draw dynamic entities in world space relative to player
    for (const ent of state.minimapEntities) {
      this.drawMinimapEntity(ctx, ent, px, pz, flashBlue);
    }

    // Draw player chevron arrow at origin (0, 0) pointing along playerYaw
    ctx.save();
    ctx.rotate(Math.PI - playerYaw);
    ctx.fillStyle = '#facc15';
    ctx.strokeStyle = '#090d16';
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(0, -4.4);
    ctx.lineTo(3.2, 3.6);
    ctx.lineTo(0, 1.8);
    ctx.lineTo(-3.2, 3.6);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    ctx.restore();

    // Update rotating North badge along inner perimeter
    const northRadius = size * 0.5 - 14;
    const nx = cx - Math.sin(camYaw) * northRadius;
    const ny = cy + Math.cos(camYaw) * northRadius;
    this.minimapNorthEl.style.left = `${nx.toFixed(1)}px`;
    this.minimapNorthEl.style.top = `${ny.toFixed(1)}px`;
  }

  private drawMinimapEntity(
    ctx: CanvasRenderingContext2D,
    ent: MinimapEntity,
    px: number,
    pz: number,
    flashBlue: boolean,
  ): void {
    const rx = ent.x - px;
    const rz = ent.z - pz;
    // Skip entities far outside radar viewport radius (~75m)
    if (rx * rx + rz * rz > 75 * 75) return;

    ctx.save();
    ctx.translate(rx, rz);

    switch (ent.type) {
      case 'vehicle': {
        if (ent.yaw !== undefined) ctx.rotate(Math.PI - ent.yaw);
        ctx.fillStyle = '#cbd5e1';
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 0.6;
        ctx.fillRect(-1.3, -2.5, 2.6, 5.0);
        ctx.strokeRect(-1.3, -2.5, 2.6, 5.0);
        break;
      }
      case 'police_car': {
        if (ent.yaw !== undefined) ctx.rotate(Math.PI - ent.yaw);
        ctx.fillStyle = flashBlue ? '#3b82f6' : '#ef4444';
        ctx.beginPath();
        ctx.arc(0, 0, 4.2, 0, Math.PI * 2);
        ctx.globalAlpha = 0.35;
        ctx.fill();
        ctx.globalAlpha = 1;

        ctx.fillStyle = flashBlue ? '#60a5fa' : '#f87171';
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 0.7;
        ctx.fillRect(-1.5, -2.8, 3.0, 5.6);
        ctx.strokeRect(-1.5, -2.8, 3.0, 5.6);
        break;
      }
      case 'police': {
        ctx.fillStyle = flashBlue ? '#3b82f6' : '#ef4444';
        ctx.beginPath();
        ctx.arc(0, 0, 3.2, 0, Math.PI * 2);
        ctx.globalAlpha = 0.32;
        ctx.fill();
        ctx.globalAlpha = 1;

        ctx.fillStyle = flashBlue ? '#60a5fa' : '#f87171';
        ctx.strokeStyle = '#090d16';
        ctx.lineWidth = 0.7;
        ctx.beginPath();
        ctx.arc(0, 0, 1.85, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        break;
      }
      case 'npc': {
        ctx.fillStyle = ent.alert ? '#fb923c' : '#94a3b8';
        ctx.beginPath();
        ctx.arc(0, 0, 1.35, 0, Math.PI * 2);
        ctx.fill();
        break;
      }
      case 'pickup': {
        ctx.fillStyle = '#4ade80';
        ctx.strokeStyle = '#052e16';
        ctx.lineWidth = 0.6;
        ctx.beginPath();
        ctx.moveTo(0, -2.2);
        ctx.lineTo(2.2, 0);
        ctx.lineTo(0, 2.2);
        ctx.lineTo(-2.2, 0);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        break;
      }
      case 'objective': {
        ctx.strokeStyle = '#facc15';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(0, 0, 3.5, 0, Math.PI * 2);
        ctx.stroke();
        break;
      }
    }

    ctx.restore();
  }
}
