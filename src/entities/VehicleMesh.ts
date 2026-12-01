import * as THREE from 'three';
import { VehicleSpec, VehicleType, Vec3 } from '../types';

export interface VehicleWheelRig {
  steerGroup: THREE.Group;
  spinGroup: THREE.Group;
  baseX: number;
  baseZ: number;
  isFront: boolean;
}

export interface VehicleMeshOptions {
  colorIndex?: number;
}

const SEDAN_COLORS = [
  0x2d6a9f, // steel blue
  0xb8333a, // cherry red
  0xd0d7de, // silver
  0x2c3e50, // midnight navy
  0x2e7d5b, // emerald green
  0xc96428, // burnt orange
];

const SPORTS_COLORS = [
  0xe62429, // racing crimson
  0xf5b800, // sunburst yellow
  0x00a8e8, // electric cyan
  0x38b000, // lime green
  0xf4f4f6, // pearl white
];

function createTextCanvasTexture(
  text: string,
  bgColor: string,
  fgColor: string,
  width = 256,
  height = 96,
  font = 'bold 54px sans-serif',
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = bgColor;
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = fgColor;
    ctx.lineWidth = 6;
    ctx.strokeRect(4, 4, width - 8, height - 8);
    ctx.fillStyle = fgColor;
    ctx.font = font;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, width * 0.5, height * 0.52);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createCheckerStripeTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 32;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const cell = 16;
    for (let x = 0; x < 256; x += cell) {
      for (let y = 0; y < 32; y += cell) {
        const isBlack = ((x / cell) + (y / cell)) % 2 === 0;
        ctx.fillStyle = isBlack ? '#1a1a1a' : '#f8f9fa';
        ctx.fillRect(x, y, cell, cell);
      }
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Procedural stylized 3D vehicle mesh for sedan, sports, taxi, and police vehicles.
 * Local coordinates follow src/types.ts convention:
 * +Z = forward, +Y = up, +X = left.
 */
export class VehicleMesh {
  readonly group = new THREE.Group();
  readonly chassisGroup = new THREE.Group();
  readonly wheels: [VehicleWheelRig, VehicleWheelRig, VehicleWheelRig, VehicleWheelRig];
  readonly type: VehicleType;
  readonly spec: VehicleSpec;

  private readonly bodyMaterials: THREE.MeshStandardMaterial[] = [];
  private readonly originalBodyColors: THREE.Color[] = [];
  private readonly trimMaterials: THREE.MeshStandardMaterial[] = [];
  private readonly glassMaterial: THREE.MeshStandardMaterial;
  private readonly headlightMat: THREE.MeshStandardMaterial;
  private readonly taillightMat: THREE.MeshStandardMaterial;
  private readonly reverseLightMat: THREE.MeshStandardMaterial;
  private readonly headlightBeams: THREE.Mesh[] = [];

  private taxiSignMat: THREE.MeshStandardMaterial | null = null;
  private sirenRedMat: THREE.MeshStandardMaterial | null = null;
  private sirenBlueMat: THREE.MeshStandardMaterial | null = null;
  private sirenRedHalo: THREE.Mesh | null = null;
  private sirenBlueHalo: THREE.Mesh | null = null;
  private sirenPointLight: THREE.PointLight | null = null;

  private readonly disposableGeos: THREE.BufferGeometry[] = [];
  private readonly disposableMats: THREE.Material[] = [];
  private readonly disposableTexs: THREE.Texture[] = [];

  private sirenPhase = 0;
  private destroyedVisual = false;
  private headlightsOn = true;

  constructor(type: VehicleType, spec: VehicleSpec, options: VehicleMeshOptions = {}) {
    this.type = type;
    this.spec = spec;
    this.group.add(this.chassisGroup);

    const colorIdx = Math.abs(options.colorIndex ?? 0);
    const primaryHex = this.pickPrimaryColor(type, colorIdx);

    const bodyMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: primaryHex,
        roughness: type === 'sports' ? 0.25 : 0.38,
        metalness: type === 'sports' ? 0.45 : 0.25,
      }),
    );
    this.registerBodyMaterial(bodyMat);

    const trimMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x1e2229,
        roughness: 0.72,
        metalness: 0.2,
      }),
    );
    this.trimMaterials.push(trimMat);

    const metalMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xcbd5e1,
        roughness: 0.28,
        metalness: 0.85,
      }),
    );

    this.glassMaterial = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x142433,
        roughness: 0.12,
        metalness: 0.55,
      }),
    );

    this.headlightMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xfff8dc,
        emissive: 0xffeaa0,
        emissiveIntensity: 1.8,
        roughness: 0.2,
      }),
    );

    this.taillightMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xb91c1c,
        emissive: 0xdc2626,
        emissiveIntensity: 0.7,
        roughness: 0.3,
      }),
    );

    this.reverseLightMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xe2e8f0,
        emissive: 0xffffff,
        emissiveIntensity: 0.0,
        roughness: 0.25,
      }),
    );

    this.buildBody(type, bodyMat, trimMat, metalMat);
    this.wheels = this.buildWheels(trimMat, metalMat);
  }

  private pickPrimaryColor(type: VehicleType, idx: number): number {
    switch (type) {
      case 'sedan':
        return SEDAN_COLORS[idx % SEDAN_COLORS.length];
      case 'sports':
        return SPORTS_COLORS[idx % SPORTS_COLORS.length];
      case 'taxi':
        return 0xf4b41a;
      case 'police':
        return 0x151b24;
    }
  }

  private registerBodyMaterial(mat: THREE.MeshStandardMaterial): void {
    this.bodyMaterials.push(mat);
    this.originalBodyColors.push(mat.color.clone());
  }

  private trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.disposableGeos.push(geo);
    return geo;
  }

  private trackMat<T extends THREE.Material>(mat: T): T {
    this.disposableMats.push(mat);
    return mat;
  }

  private trackTex<T extends THREE.Texture>(tex: T): T {
    this.disposableTexs.push(tex);
    return tex;
  }

  private addBox(
    parent: THREE.Object3D,
    w: number,
    h: number,
    d: number,
    x: number,
    y: number,
    z: number,
    mat: THREE.Material,
    castShadow = true,
    rotX = 0,
  ): THREE.Mesh {
    const geo = this.trackGeo(new THREE.BoxGeometry(w, h, d));
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(x, y, z);
    if (rotX !== 0) mesh.rotation.x = rotX;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  }

  private buildBody(
    type: VehicleType,
    bodyMat: THREE.MeshStandardMaterial,
    trimMat: THREE.MeshStandardMaterial,
    metalMat: THREE.MeshStandardMaterial,
  ): void {
    const hw = this.spec.halfExtents.x;
    const hh = this.spec.halfExtents.y;
    const hl = this.spec.halfExtents.z;

    const fullW = hw * 2;
    const fullL = hl * 2;

    // Lower chassis tub (sits cleanly above wheels/ground clearance)
    const lowerH = type === 'sports' ? hh * 1.1 : hh * 1.18;
    const lowerY = -hh * 0.14;
    this.addBox(this.chassisGroup, fullW * 0.96, lowerH, fullL * 0.96, 0, lowerY, 0, bodyMat);

    // Side skirts / rocker panels
    this.addBox(
      this.chassisGroup,
      fullW * 1.0,
      0.13,
      this.spec.wheelBaseHalf * 1.32,
      0,
      lowerY - lowerH * 0.42,
      0,
      trimMat,
      false,
    );

    // Front & rear bumpers
    const bumperH = 0.22;
    const bumperY = lowerY - lowerH * 0.26;
    this.addBox(this.chassisGroup, fullW * 0.99, bumperH, 0.24, 0, bumperY, hl - 0.05, trimMat);
    this.addBox(this.chassisGroup, fullW * 0.99, bumperH, 0.24, 0, bumperY, -hl + 0.05, trimMat);

    // Front grille
    this.addBox(
      this.chassisGroup,
      fullW * 0.56,
      0.16,
      0.06,
      0,
      lowerY + 0.02,
      hl - 0.01,
      type === 'sports' ? trimMat : metalMat,
      false,
    );

    // Cabin & Greenhouse (proportioned by vehicle type)
    const cabinW = type === 'sports' ? fullW * 0.82 : fullW * 0.84;
    const cabinH = type === 'sports' ? 0.42 : 0.54;
    const cabinL = type === 'sports' ? fullL * 0.44 : fullL * 0.5;
    const cabinY = lowerY + lowerH * 0.5 + cabinH * 0.46;
    const cabinZ = type === 'sports' ? -0.18 : -0.1;

    // Police has iconic white roof & white side doors
    if (type === 'police') {
      const whiteMat = this.trackMat(
        new THREE.MeshStandardMaterial({
          color: 0xf1f5f9,
          roughness: 0.35,
          metalness: 0.2,
        }),
      );
      this.registerBodyMaterial(whiteMat);

      // White doors along left & right flanks
      this.addBox(
        this.chassisGroup,
        fullW * 0.985,
        lowerH * 0.86,
        cabinL * 0.95,
        0,
        lowerY + 0.02,
        cabinZ,
        whiteMat,
      );
      // Roof cap
      this.addBox(
        this.chassisGroup,
        cabinW * 0.96,
        0.1,
        cabinL * 0.88,
        0,
        cabinY + cabinH * 0.46,
        cabinZ,
        whiteMat,
      );
      // Cabin core
      this.addBox(this.chassisGroup, cabinW, cabinH * 0.88, cabinL, 0, cabinY, cabinZ, whiteMat);

      // Police door text decals
      const decalTex = this.trackTex(
        createTextCanvasTexture('POLICE', '#f1f5f9', '#0f172a', 256, 80, 'bold 46px sans-serif'),
      );
      const decalMat = this.trackMat(
        new THREE.MeshStandardMaterial({ map: decalTex, roughness: 0.4 }),
      );
      this.addBox(this.chassisGroup, fullW * 1.0, 0.2, 0.85, 0, lowerY + 0.06, cabinZ, decalMat, false);

      // Front push-bar / bullbar
      const barY = lowerY + 0.02;
      this.addBox(this.chassisGroup, fullW * 0.56, 0.07, 0.14, 0, barY + 0.12, hl + 0.07, trimMat);
      this.addBox(this.chassisGroup, fullW * 0.56, 0.07, 0.14, 0, barY - 0.06, hl + 0.07, trimMat);
      this.addBox(this.chassisGroup, 0.08, 0.34, 0.12, hw * 0.38, barY + 0.02, hl + 0.06, trimMat);
      this.addBox(this.chassisGroup, 0.08, 0.34, 0.12, -hw * 0.38, barY + 0.02, hl + 0.06, trimMat);

      // Roof lightbar (left = red, right = blue)
      this.buildPoliceLightbar(cabinY + cabinH * 0.5 + 0.08, cabinZ - 0.05, trimMat);
    } else {
      // Standard cabin
      this.addBox(this.chassisGroup, cabinW, cabinH, cabinL, 0, cabinY, cabinZ, bodyMat);
    }

    // Front & rear windshields (recessed slightly wider/longer glass band)
    this.addBox(
      this.chassisGroup,
      cabinW * 0.92,
      cabinH * 0.72,
      cabinL * 1.02,
      0,
      cabinY - 0.02,
      cabinZ,
      this.glassMaterial,
      false,
    );
    // Side window band
    this.addBox(
      this.chassisGroup,
      cabinW * 1.02,
      cabinH * 0.66,
      cabinL * 0.78,
      0,
      cabinY,
      cabinZ,
      this.glassMaterial,
      false,
    );

    // Side mirrors
    const mirrorZ = cabinZ + cabinL * 0.38;
    const mirrorY = lowerY + lowerH * 0.52;
    this.addBox(this.chassisGroup, 0.18, 0.1, 0.14, hw * 0.96, mirrorY, mirrorZ, trimMat, false);
    this.addBox(this.chassisGroup, 0.18, 0.1, 0.14, -hw * 0.96, mirrorY, mirrorZ, trimMat, false);

    // Vehicle-type specific accents
    if (type === 'sports') {
      const stripeMat = this.trackMat(
        new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.25, metalness: 0.3 }),
      );
      this.addBox(this.chassisGroup, 0.16, 0.02, fullL * 0.9, 0.16, lowerY + lowerH * 0.5 + 0.01, 0, stripeMat, false);
      this.addBox(this.chassisGroup, 0.16, 0.02, fullL * 0.9, -0.16, lowerY + lowerH * 0.5 + 0.01, 0, stripeMat, false);
      this.addBox(this.chassisGroup, 0.16, 0.02, cabinL * 0.92, 0.16, cabinY + cabinH * 0.5 + 0.01, cabinZ, stripeMat, false);
      this.addBox(this.chassisGroup, 0.16, 0.02, cabinL * 0.92, -0.16, cabinY + cabinH * 0.5 + 0.01, cabinZ, stripeMat, false);

      // Front aero splitter
      this.addBox(this.chassisGroup, fullW * 1.02, 0.06, 0.34, 0, bumperY - 0.09, hl + 0.02, trimMat);

      // Rear GT spoiler wing + struts
      const wingY = lowerY + lowerH * 0.5 + 0.26;
      const wingZ = -hl + 0.22;
      this.addBox(this.chassisGroup, fullW * 0.94, 0.06, 0.28, 0, wingY, wingZ, trimMat);
      this.addBox(this.chassisGroup, 0.07, 0.24, 0.14, hw * 0.5, wingY - 0.14, wingZ, trimMat);
      this.addBox(this.chassisGroup, 0.07, 0.24, 0.14, -hw * 0.5, wingY - 0.14, wingZ, trimMat);

      // Quad exhaust tips
      for (const ex of [-0.48, -0.34, 0.34, 0.48]) {
        this.addBox(this.chassisGroup, 0.08, 0.08, 0.14, ex, bumperY - 0.03, -hl - 0.04, metalMat, false);
      }
    } else if (type === 'taxi') {
      // Checkered taxi flank strip
      const checkerTex = this.trackTex(createCheckerStripeTexture());
      const checkerMat = this.trackMat(
        new THREE.MeshStandardMaterial({ map: checkerTex, roughness: 0.45 }),
      );
      this.addBox(this.chassisGroup, fullW * 0.98, 0.14, cabinL * 1.15, 0, lowerY + 0.06, cabinZ, checkerMat, false);

      // Glowing TAXI roof sign
      const taxiTex = this.trackTex(
        createTextCanvasTexture('TAXI', '#fbbf24', '#111827', 256, 96, 'bold 62px sans-serif'),
      );
      this.taxiSignMat = this.trackMat(
        new THREE.MeshStandardMaterial({
          map: taxiTex,
          emissive: 0xf59e0b,
          emissiveMap: taxiTex,
          emissiveIntensity: 1.2,
          roughness: 0.3,
        }),
      );
      this.addBox(
        this.chassisGroup,
        0.58,
        0.18,
        0.24,
        0,
        cabinY + cabinH * 0.5 + 0.1,
        cabinZ + 0.1,
        this.taxiSignMat,
      );
    }

    // Headlights (front left & right)
    const lightY = lowerY + 0.07;
    const hlX = hw * 0.66;
    this.addBox(this.chassisGroup, 0.32, 0.14, 0.08, hlX, lightY, hl - 0.01, this.headlightMat, false);
    this.addBox(this.chassisGroup, 0.32, 0.14, 0.08, -hlX, lightY, hl - 0.01, this.headlightMat, false);

    // Subtle additive ground light beams for headlights
    const beamGeo = this.trackGeo(new THREE.ConeGeometry(0.78, 4.4, 12, 1, true));
    beamGeo.translate(0, -2.2, 0);
    beamGeo.rotateX(-Math.PI / 2);
    const beamMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        color: 0xfff5cc,
        transparent: true,
        opacity: 0.055,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      }),
    );
    for (const side of [hlX, -hlX]) {
      const beam = new THREE.Mesh(beamGeo, beamMat);
      beam.position.set(side, lightY - 0.04, hl + 0.04);
      beam.rotation.x = 0.08;
      this.chassisGroup.add(beam);
      this.headlightBeams.push(beam);
    }

    // Taillights / Brake lights + Reverse lights
    this.addBox(this.chassisGroup, 0.36, 0.14, 0.08, hlX, lightY + 0.02, -hl + 0.01, this.taillightMat, false);
    this.addBox(this.chassisGroup, 0.36, 0.14, 0.08, -hlX, lightY + 0.02, -hl + 0.01, this.taillightMat, false);
    this.addBox(this.chassisGroup, 0.14, 0.08, 0.07, hlX - 0.24, lightY + 0.01, -hl + 0.01, this.reverseLightMat, false);
    this.addBox(this.chassisGroup, 0.14, 0.08, 0.07, -hlX + 0.24, lightY + 0.01, -hl + 0.01, this.reverseLightMat, false);
  }

  private buildPoliceLightbar(y: number, z: number, trimMat: THREE.Material): void {
    // Central dark bridge
    this.addBox(this.chassisGroup, 0.36, 0.1, 0.22, 0, y, z, trimMat);

    this.sirenRedMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: 0xdc2626,
        emissive: 0xff1e38,
        emissiveIntensity: 0.25,
        roughness: 0.2,
      }),
    );
    this.sirenBlueMat = this.trackMat(
      new THREE.MeshStandardMaterial({
        color: 0x2563eb,
        emissive: 0x1e88ff,
        emissiveIntensity: 0.25,
        roughness: 0.2,
      }),
    );

    this.addBox(this.chassisGroup, 0.36, 0.12, 0.22, 0.36, y, z, this.sirenRedMat, false);
    this.addBox(this.chassisGroup, 0.36, 0.12, 0.22, -0.36, y, z, this.sirenBlueMat, false);

    // Additive strobe halo spheres (only visible when siren is active)
    const haloGeo = this.trackGeo(new THREE.SphereGeometry(0.45, 10, 8));
    const redHaloMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        color: 0xff2a4b,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    const blueHaloMat = this.trackMat(
      new THREE.MeshBasicMaterial({
        color: 0x2b8aff,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );

    this.sirenRedHalo = new THREE.Mesh(haloGeo, redHaloMat);
    this.sirenRedHalo.position.set(0.36, y + 0.04, z);
    this.sirenRedHalo.visible = false;
    this.chassisGroup.add(this.sirenRedHalo);

    this.sirenBlueHalo = new THREE.Mesh(haloGeo, blueHaloMat);
    this.sirenBlueHalo.position.set(-0.36, y + 0.04, z);
    this.sirenBlueHalo.visible = false;
    this.chassisGroup.add(this.sirenBlueHalo);

    this.sirenPointLight = new THREE.PointLight(0xff2a4b, 0, 14, 1.8);
    this.sirenPointLight.position.set(0, y + 0.35, z);
    this.chassisGroup.add(this.sirenPointLight);
  }

  private buildWheels(
    tireMat: THREE.Material,
    rimMat: THREE.Material,
  ): [VehicleWheelRig, VehicleWheelRig, VehicleWheelRig, VehicleWheelRig] {
    const r = this.spec.wheelRadius;
    const w = this.spec.wheelWidth;
    const tireGeo = this.trackGeo(new THREE.CylinderGeometry(r, r, w, 18));
    tireGeo.rotateZ(Math.PI / 2);

    const rimGeo = this.trackGeo(new THREE.CylinderGeometry(r * 0.58, r * 0.58, w * 1.04, 12));
    rimGeo.rotateZ(Math.PI / 2);

    const spokeGeo = this.trackGeo(new THREE.BoxGeometry(w * 1.07, r * 0.95, r * 0.16));

    const positions: Array<{ x: number; z: number; isFront: boolean }> = [
      { x: this.spec.trackHalf, z: this.spec.wheelBaseHalf, isFront: true },   // FL (+X, +Z)
      { x: -this.spec.trackHalf, z: this.spec.wheelBaseHalf, isFront: true },  // FR (-X, +Z)
      { x: this.spec.trackHalf, z: -this.spec.wheelBaseHalf, isFront: false }, // RL (+X, -Z)
      { x: -this.spec.trackHalf, z: -this.spec.wheelBaseHalf, isFront: false },// RR (-X, -Z)
    ];

    const rigs = positions.map((p) => {
      const steerGroup = new THREE.Group();
      steerGroup.position.set(p.x, -this.spec.halfExtents.y + 0.06, p.z);

      const spinGroup = new THREE.Group();
      const tire = new THREE.Mesh(tireGeo, tireMat);
      tire.castShadow = true;
      tire.receiveShadow = true;
      spinGroup.add(tire);

      const rim = new THREE.Mesh(rimGeo, rimMat);
      spinGroup.add(rim);

      const spoke1 = new THREE.Mesh(spokeGeo, rimMat);
      const spoke2 = new THREE.Mesh(spokeGeo, rimMat);
      spoke2.rotation.x = Math.PI / 2;
      spinGroup.add(spoke1, spoke2);

      steerGroup.add(spinGroup);
      this.group.add(steerGroup);

      return {
        steerGroup,
        spinGroup,
        baseX: p.x,
        baseZ: p.z,
        isFront: p.isFront,
      };
    });

    return rigs as [VehicleWheelRig, VehicleWheelRig, VehicleWheelRig, VehicleWheelRig];
  }

  setTransform(pos: Vec3, quat: { x: number; y: number; z: number; w: number }): void {
    this.group.position.set(pos.x, pos.y, pos.z);
    this.group.quaternion.set(quat.x, quat.y, quat.z, quat.w);
  }

  setWheelState(index: 0 | 1 | 2 | 3, localY: number, steerRad: number, spinDeltaRad: number): void {
    const rig = this.wheels[index];
    rig.steerGroup.position.y = localY;
    rig.steerGroup.rotation.y = rig.isFront ? steerRad : 0;
    rig.spinGroup.rotation.x += spinDeltaRad;
  }

  setLightsState(braking: boolean, reversing: boolean, headlightsOn: boolean): void {
    this.headlightsOn = headlightsOn && !this.destroyedVisual;

    if (this.destroyedVisual) {
      this.headlightMat.emissiveIntensity = 0;
      this.taillightMat.emissiveIntensity = 0;
      this.reverseLightMat.emissiveIntensity = 0;
      if (this.taxiSignMat) this.taxiSignMat.emissiveIntensity = 0;
      for (const b of this.headlightBeams) b.visible = false;
      return;
    }

    this.headlightMat.emissiveIntensity = this.headlightsOn ? 1.8 : 0.15;
    for (const b of this.headlightBeams) b.visible = this.headlightsOn;

    this.taillightMat.emissiveIntensity = braking ? 2.8 : this.headlightsOn ? 0.75 : 0.2;
    this.reverseLightMat.emissiveIntensity = reversing ? 2.2 : 0;
    if (this.taxiSignMat) this.taxiSignMat.emissiveIntensity = 1.25;
  }

  updateSiren(active: boolean, dt: number): void {
    if (!this.sirenRedMat || !this.sirenBlueMat) return;
    if (!active || this.destroyedVisual) {
      this.sirenRedMat.emissiveIntensity = 0.15;
      this.sirenBlueMat.emissiveIntensity = 0.15;
      if (this.sirenRedHalo) this.sirenRedHalo.visible = false;
      if (this.sirenBlueHalo) this.sirenBlueHalo.visible = false;
      if (this.sirenPointLight) this.sirenPointLight.intensity = 0;
      return;
    }

    this.sirenPhase = (this.sirenPhase + dt * 7.5) % 2;
    const redOn = this.sirenPhase < 1;
    // Double-pulse strobe per side
    const subPhase = this.sirenPhase % 1;
    const pulse = subPhase < 0.35 || (subPhase > 0.5 && subPhase < 0.85) ? 1 : 0.25;

    const redIntensity = redOn ? 3.8 * pulse : 0.15;
    const blueIntensity = !redOn ? 3.8 * pulse : 0.15;

    this.sirenRedMat.emissiveIntensity = redIntensity;
    this.sirenBlueMat.emissiveIntensity = blueIntensity;

    if (this.sirenRedHalo) {
      this.sirenRedHalo.visible = redOn;
      (this.sirenRedHalo.material as THREE.MeshBasicMaterial).opacity = redOn ? 0.45 * pulse : 0;
    }
    if (this.sirenBlueHalo) {
      this.sirenBlueHalo.visible = !redOn;
      (this.sirenBlueHalo.material as THREE.MeshBasicMaterial).opacity = !redOn ? 0.45 * pulse : 0;
    }
    if (this.sirenPointLight) {
      this.sirenPointLight.color.setHex(redOn ? 0xff2a4b : 0x2b8aff);
      this.sirenPointLight.intensity = 3.2 * pulse;
    }
  }

  setDestroyed(destroyed: boolean): void {
    if (this.destroyedVisual === destroyed) return;
    this.destroyedVisual = destroyed;

    if (destroyed) {
      for (const mat of this.bodyMaterials) {
        mat.color.setHex(0x272322);
        mat.roughness = 0.92;
        mat.metalness = 0.1;
      }
      this.glassMaterial.color.setHex(0x0c0c0e);
      this.glassMaterial.roughness = 0.85;
      this.setLightsState(false, false, false);
      this.updateSiren(false, 0);
    } else {
      this.bodyMaterials.forEach((mat, i) => {
        mat.color.copy(this.originalBodyColors[i]);
        mat.roughness = this.type === 'sports' ? 0.25 : 0.38;
        mat.metalness = this.type === 'sports' ? 0.45 : 0.25;
      });
      this.glassMaterial.color.setHex(0x142433);
      this.glassMaterial.roughness = 0.12;
    }
  }

  getHoodWorldPosition(out: THREE.Vector3): THREE.Vector3 {
    out.set(0, this.spec.halfExtents.y * 0.45, this.spec.halfExtents.z * 0.68);
    return this.group.localToWorld(out);
  }

  getRearWheelWorldPosition(side: 'left' | 'right', out: THREE.Vector3): THREE.Vector3 {
    const x = side === 'left' ? this.spec.trackHalf : -this.spec.trackHalf;
    out.set(x, -this.spec.halfExtents.y * 0.65, -this.spec.wheelBaseHalf);
    return this.group.localToWorld(out);
  }

  dispose(): void {
    this.sirenPointLight?.dispose();
    for (const g of this.disposableGeos) g.dispose();
    for (const m of this.disposableMats) m.dispose();
    for (const t of this.disposableTexs) t.dispose();
    this.group.removeFromParent();
  }
}

type ParticleKind = 'dust' | 'smoke' | 'fire' | 'fireball' | 'spark';

interface ParticleEntry {
  active: boolean;
  kind: ParticleKind;
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  velocity: THREE.Vector3;
  gravity: number;
  age: number;
  life: number;
  startScale: number;
  endScale: number;
  startOpacity: number;
}

interface ShockwaveEntry {
  active: boolean;
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  age: number;
  life: number;
  maxScale: number;
}

/**
 * Pooled particle and VFX helper for tire drift dust, engine smoke, engine fire,
 * explosion fireballs, sparks, and expanding ground shockwave rings.
 */
export class VehicleParticleManager {
  readonly group = new THREE.Group();

  private readonly particles: ParticleEntry[] = [];
  private readonly shockwaves: ShockwaveEntry[] = [];
  private readonly sphereGeo: THREE.SphereGeometry;
  private readonly ringGeo: THREE.RingGeometry;

  constructor(maxParticles = 220, maxShockwaves = 8) {
    this.sphereGeo = new THREE.SphereGeometry(0.35, 8, 6);
    this.ringGeo = new THREE.RingGeometry(0.65, 1.0, 28);
    this.ringGeo.rotateX(-Math.PI / 2);

    for (let i = 0; i < maxParticles; i++) {
      const material = new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(this.sphereGeo, material);
      mesh.visible = false;
      this.group.add(mesh);
      this.particles.push({
        active: false,
        kind: 'smoke',
        mesh,
        material,
        velocity: new THREE.Vector3(),
        gravity: 0,
        age: 0,
        life: 1,
        startScale: 1,
        endScale: 2,
        startOpacity: 0.5,
      });
    }

    for (let i = 0; i < maxShockwaves; i++) {
      const material = new THREE.MeshBasicMaterial({
        color: 0xffb347,
        transparent: true,
        opacity: 0,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
      });
      const mesh = new THREE.Mesh(this.ringGeo, material);
      mesh.visible = false;
      this.group.add(mesh);
      this.shockwaves.push({
        active: false,
        mesh,
        material,
        age: 0,
        life: 0.45,
        maxScale: 9,
      });
    }
  }

  private allocParticle(): ParticleEntry | null {
    let oldest: ParticleEntry | null = null;
    let oldestProgress = -1;
    for (const p of this.particles) {
      if (!p.active) return p;
      const prog = p.age / p.life;
      if (prog > oldestProgress) {
        oldestProgress = prog;
        oldest = p;
      }
    }
    return oldest;
  }

  private spawnParticle(
    kind: ParticleKind,
    pos: Vec3,
    vx: number,
    vy: number,
    vz: number,
    colorHex: number,
    life: number,
    startScale: number,
    endScale: number,
    startOpacity: number,
    gravity: number,
    additive = false,
  ): void {
    const p = this.allocParticle();
    if (!p) return;

    p.active = true;
    p.kind = kind;
    p.age = 0;
    p.life = life;
    p.startScale = startScale;
    p.endScale = endScale;
    p.startOpacity = startOpacity;
    p.gravity = gravity;
    p.velocity.set(vx, vy, vz);

    p.material.color.setHex(colorHex);
    p.material.opacity = startOpacity;
    p.material.blending = additive ? THREE.AdditiveBlending : THREE.NormalBlending;

    p.mesh.position.set(pos.x, pos.y, pos.z);
    p.mesh.scale.setScalar(startScale);
    p.mesh.visible = true;
  }

  emitDriftDust(pos: Vec3): void {
    this.spawnParticle(
      'dust',
      {
        x: pos.x + (Math.random() - 0.5) * 0.25,
        y: pos.y + 0.08,
        z: pos.z + (Math.random() - 0.5) * 0.25,
      },
      (Math.random() - 0.5) * 1.1,
      0.5 + Math.random() * 0.6,
      (Math.random() - 0.5) * 1.1,
      0xcbd5e1,
      0.55 + Math.random() * 0.25,
      0.45,
      1.65,
      0.42,
      -0.2,
    );
  }

  emitDamageSmoke(pos: Vec3, heavy: boolean): void {
    const color = heavy ? 0x1e1e20 : 0x6b7280;
    this.spawnParticle(
      'smoke',
      {
        x: pos.x + (Math.random() - 0.5) * 0.3,
        y: pos.y + 0.1,
        z: pos.z + (Math.random() - 0.5) * 0.3,
      },
      (Math.random() - 0.5) * 0.8,
      1.7 + Math.random() * 1.2,
      (Math.random() - 0.5) * 0.8,
      color,
      heavy ? 1.1 : 0.85,
      heavy ? 0.6 : 0.42,
      heavy ? 2.4 : 1.7,
      heavy ? 0.68 : 0.44,
      0.35,
    );
  }

  emitEngineFire(pos: Vec3): void {
    const flameColors = [0xff5500, 0xff8800, 0xffcc22];
    const color = flameColors[Math.floor(Math.random() * flameColors.length)];
    this.spawnParticle(
      'fire',
      {
        x: pos.x + (Math.random() - 0.5) * 0.38,
        y: pos.y + 0.12,
        z: pos.z + (Math.random() - 0.5) * 0.38,
      },
      (Math.random() - 0.5) * 0.9,
      2.2 + Math.random() * 1.6,
      (Math.random() - 0.5) * 0.9,
      color,
      0.38 + Math.random() * 0.22,
      0.65,
      0.18,
      0.88,
      0.8,
      true,
    );
  }

  spawnExplosion(origin: Vec3, radius = 9.0): void {
    // Core fireball puffs
    for (let i = 0; i < 16; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 1.5 + Math.random() * 4.5;
      const colors = [0xfff3b0, 0xff9f1c, 0xff4500];
      this.spawnParticle(
        'fireball',
        {
          x: origin.x + (Math.random() - 0.5) * 0.8,
          y: origin.y + 0.35 + Math.random() * 0.6,
          z: origin.z + (Math.random() - 0.5) * 0.8,
        },
        Math.cos(ang) * spd,
        2.5 + Math.random() * 5.0,
        Math.sin(ang) * spd,
        colors[i % colors.length],
        0.55 + Math.random() * 0.35,
        1.2,
        3.4 + Math.random() * 1.4,
        0.92,
        1.5,
        true,
      );
    }

    // Thick rising explosion smoke
    for (let i = 0; i < 14; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 1.0 + Math.random() * 3.5;
      this.spawnParticle(
        'smoke',
        {
          x: origin.x + (Math.random() - 0.5) * 1.2,
          y: origin.y + 0.5,
          z: origin.z + (Math.random() - 0.5) * 1.2,
        },
        Math.cos(ang) * spd,
        2.4 + Math.random() * 3.8,
        Math.sin(ang) * spd,
        0x1f2124,
        1.4 + Math.random() * 0.7,
        1.1,
        3.8,
        0.75,
        0.5,
      );
    }

    // Glowing flying sparks
    for (let i = 0; i < 18; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 6 + Math.random() * 10;
      this.spawnParticle(
        'spark',
        { x: origin.x, y: origin.y + 0.45, z: origin.z },
        Math.cos(ang) * spd,
        5 + Math.random() * 8,
        Math.sin(ang) * spd,
        0xffd166,
        0.45 + Math.random() * 0.35,
        0.24,
        0.05,
        1.0,
        -18,
        true,
      );
    }

    // Expanding ground shockwave ring
    const sw = this.shockwaves.find((s) => !s.active) ?? this.shockwaves[0];
    if (sw) {
      sw.active = true;
      sw.age = 0;
      sw.life = 0.42;
      sw.maxScale = Math.max(5.5, radius * 1.05);
      sw.mesh.position.set(origin.x, Math.max(0.12, origin.y - 0.65), origin.z);
      sw.mesh.scale.setScalar(0.5);
      sw.material.opacity = 0.85;
      sw.mesh.visible = true;
    }
  }

  update(dt: number): void {
    for (const p of this.particles) {
      if (!p.active) continue;
      p.age += dt;
      if (p.age >= p.life) {
        p.active = false;
        p.mesh.visible = false;
        continue;
      }
      const t = p.age / p.life;
      p.velocity.y += p.gravity * dt;
      p.mesh.position.addScaledVector(p.velocity, dt);
      const scale = p.startScale + (p.endScale - p.startScale) * t;
      p.mesh.scale.setScalar(scale);
      p.material.opacity = p.startOpacity * (1 - t);
    }

    for (const sw of this.shockwaves) {
      if (!sw.active) continue;
      sw.age += dt;
      if (sw.age >= sw.life) {
        sw.active = false;
        sw.mesh.visible = false;
        continue;
      }
      const t = sw.age / sw.life;
      const eased = 1 - Math.pow(1 - t, 3);
      sw.mesh.scale.setScalar(0.5 + (sw.maxScale - 0.5) * eased);
      sw.material.opacity = 0.85 * (1 - t);
    }
  }

  clear(): void {
    for (const p of this.particles) {
      p.active = false;
      p.mesh.visible = false;
    }
    for (const sw of this.shockwaves) {
      sw.active = false;
      sw.mesh.visible = false;
    }
  }

  dispose(): void {
    this.clear();
    this.sphereGeo.dispose();
    this.ringGeo.dispose();
    for (const p of this.particles) p.material.dispose();
    for (const sw of this.shockwaves) sw.material.dispose();
    this.group.removeFromParent();
  }
}
