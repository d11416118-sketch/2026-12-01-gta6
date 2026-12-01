import * as THREE from 'three';
import {
  CollisionGroups,
  SignalColor,
  TrafficLightPhase,
  Vec3,
} from '../types';
import {
  BuildingDef,
  BuildingStyle,
  CityLayout,
  RoadAxis,
  TrafficLightPoleDef,
} from './CityLayout';
import { PhysicsWorld } from '../core/PhysicsWorld';

interface Disposable {
  dispose(): void;
}

interface BuildingMaterialEntry {
  sideMat: THREE.MeshStandardMaterial;
  roofMat: THREE.MeshStandardMaterial;
}

interface TrafficPoleSignalEntry {
  intersectionIndex: number;
  axis: RoadAxis;
  redIndices: [number, number];
  yellowIndices: [number, number];
  greenIndices: [number, number];
}

interface FountainDroplet {
  angle: number;
  phase: number;
  speed: number;
  radialSpeed: number;
  peakHeight: number;
  size: number;
}

interface BeaconEntry {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  phase: number;
}

const SIGNAL_COLORS_ON: Record<SignalColor, THREE.Color> = {
  red: new THREE.Color('#ff2b2b'),
  yellow: new THREE.Color('#ffbe0b'),
  green: new THREE.Color('#18e86b'),
};

const SIGNAL_COLORS_OFF: Record<SignalColor, THREE.Color> = {
  red: new THREE.Color('#2a0d0d'),
  yellow: new THREE.Color('#2a2109'),
  green: new THREE.Color('#092715'),
};

/**
 * Generates and manages the stylized miniature GTA sandbox city geometry,
 * static Rapier colliders, instanced foliage/lamps, park fountain, and live
 * intersection traffic signal visuals strictly driven by `CityLayout`.
 */
export class CityBuilder {
  readonly group: THREE.Group;

  private readonly scene: THREE.Scene;
  private readonly physics: PhysicsWorld;
  private readonly layout: CityLayout;

  private readonly disposables: Disposable[] = [];
  private readonly buildingMatCache = new Map<string, BuildingMaterialEntry>();
  private readonly buildingMeshes: THREE.Mesh[] = [];
  private readonly staticColliderHandles: number[] = [];
  private readonly staticBodyHandles: number[] = [];

  private signalLensMesh: THREE.InstancedMesh | null = null;
  private readonly trafficPoleSignals: TrafficPoleSignalEntry[] = [];
  private readonly lastIntersectionPhase: Array<TrafficLightPhase | null> = [];

  private fountainWaterMesh: THREE.Mesh | null = null;
  private fountainDropletsMesh: THREE.InstancedMesh | null = null;
  private readonly fountainDroplets: FountainDroplet[] = [];
  private readonly beacons: BeaconEntry[] = [];

  private readonly tmpDummy = new THREE.Object3D();
  private built = false;

  constructor(
    scene: THREE.Scene,
    physics: PhysicsWorld,
    cityLayout: CityLayout,
    autoBuild = true,
  ) {
    this.scene = scene;
    this.physics = physics;
    this.layout = cityLayout;
    this.group = new THREE.Group();
    this.group.name = 'CityWorld';
    this.scene.add(this.group);

    if (autoBuild) {
      this.build();
    }
  }

  /**
   * Builds (or rebuilds) all city geometry, procedural textures, instanced props,
   * and matching static Rapier physics colliders.
   */
  build(): void {
    if (this.built) {
      this.clearWorld();
    }

    this.buildGroundAndHarbor();
    this.buildRoadsAndMarkings();
    this.buildSidewalksAndAprons();
    this.buildPark();
    this.buildBuildings();
    this.buildStreetLamps();
    this.buildTrafficLights();

    this.lastIntersectionPhase.length = this.layout.intersections.length;
    this.lastIntersectionPhase.fill(null);
    this.updateTrafficLights(0);

    this.built = true;
  }

  /**
   * Updates animated city visuals (traffic signal phases, fountain water spray,
   * and rooftop antenna warning beacons).
   */
  update(dt: number, simTimeSec: number): void {
    this.updateTrafficLights(simTimeSec);
    this.updateFountain(dt, simTimeSec);
    this.updateBeacons(simTimeSec);
  }

  /**
   * Updates all intersection traffic light red/yellow/green signal lenses
   * according to `CityLayout.getTrafficLightPhase`.
   */
  updateTrafficLights(simTimeSec: number): void {
    if (!this.signalLensMesh) return;

    const changedIntersections = new Set<number>();
    for (let i = 0; i < this.layout.intersections.length; i++) {
      const phase = this.layout.getTrafficLightPhase(simTimeSec, i);
      if (this.lastIntersectionPhase[i] !== phase) {
        this.lastIntersectionPhase[i] = phase;
        changedIntersections.add(i);
      }
    }

    if (changedIntersections.size === 0) return;

    for (const pole of this.trafficPoleSignals) {
      if (!changedIntersections.has(pole.intersectionIndex)) continue;
      const sig = this.layout.getSignalForAxis(simTimeSec, pole.axis, pole.intersectionIndex);

      const rColor = sig === 'red' ? SIGNAL_COLORS_ON.red : SIGNAL_COLORS_OFF.red;
      const yColor = sig === 'yellow' ? SIGNAL_COLORS_ON.yellow : SIGNAL_COLORS_OFF.yellow;
      const gColor = sig === 'green' ? SIGNAL_COLORS_ON.green : SIGNAL_COLORS_OFF.green;

      this.signalLensMesh.setColorAt(pole.redIndices[0], rColor);
      this.signalLensMesh.setColorAt(pole.redIndices[1], rColor);
      this.signalLensMesh.setColorAt(pole.yellowIndices[0], yColor);
      this.signalLensMesh.setColorAt(pole.yellowIndices[1], yColor);
      this.signalLensMesh.setColorAt(pole.greenIndices[0], gColor);
      this.signalLensMesh.setColorAt(pole.greenIndices[1], gColor);
    }

    if (this.signalLensMesh.instanceColor) {
      this.signalLensMesh.instanceColor.needsUpdate = true;
    }
  }

  getBuildingMeshes(): readonly THREE.Mesh[] {
    return this.buildingMeshes;
  }

  getStaticColliderCount(): number {
    return this.staticColliderHandles.length;
  }

  dispose(): void {
    this.clearWorld();
    this.scene.remove(this.group);
  }

  // ---------------------------------------------------------------------------
  // Ground, Ocean Skirt & Perimeter Containment
  // ---------------------------------------------------------------------------

  private buildGroundAndHarbor(): void {
    // Physics ground top at y = 0
    const groundCol = this.physics.createGroundPlane(204, 204, 0, {
      friction: 0.92,
      restitution: 0.04,
      entityId: 'ground',
    });
    this.trackStaticCollider(groundCol);

    // Stylized distant ocean / island surrounding plane
    const oceanGeo = new THREE.PlaneGeometry(760, 760);
    oceanGeo.rotateX(-Math.PI / 2);
    const oceanMat = new THREE.MeshStandardMaterial({
      color: '#1b4d6e',
      roughness: 0.35,
      metalness: 0.12,
    });
    const oceanMesh = new THREE.Mesh(oceanGeo, oceanMat);
    oceanMesh.position.y = -0.65;
    oceanMesh.receiveShadow = false;
    this.group.add(oceanMesh);
    this.disposables.push(oceanGeo, oceanMat);

    // City base slab at y = 0
    const baseGeo = new THREE.PlaneGeometry(200, 200);
    baseGeo.rotateX(-Math.PI / 2);
    const baseMat = new THREE.MeshStandardMaterial({
      color: '#46505b',
      roughness: 0.92,
      metalness: 0.04,
    });
    const baseMesh = new THREE.Mesh(baseGeo, baseMat);
    baseMesh.position.y = 0;
    baseMesh.receiveShadow = true;
    this.group.add(baseMesh);
    this.disposables.push(baseGeo, baseMat);

    // Stylized concrete seawall / city perimeter containment at +-96.5m
    const wallOffset = 96.5;
    const wallSpan = 194;
    const wallHeight = 2.6;
    const wallThickness = 1.2;
    const wallMat = new THREE.MeshStandardMaterial({
      color: '#6b7280',
      roughness: 0.85,
      metalness: 0.08,
    });
    const capMat = new THREE.MeshStandardMaterial({
      color: '#cbd5e1',
      roughness: 0.65,
      metalness: 0.1,
    });
    this.disposables.push(wallMat, capMat);

    const wallDefs: Array<{
      id: string;
      cx: number;
      cz: number;
      sx: number;
      sz: number;
    }> = [
      { id: 'perimeter_n', cx: 0, cz: -wallOffset, sx: wallSpan, sz: wallThickness },
      { id: 'perimeter_s', cx: 0, cz: wallOffset, sx: wallSpan, sz: wallThickness },
      { id: 'perimeter_w', cx: -wallOffset, cz: 0, sx: wallThickness, sz: wallSpan },
      { id: 'perimeter_e', cx: wallOffset, cz: 0, sx: wallThickness, sz: wallSpan },
    ];

    for (const w of wallDefs) {
      const geo = new THREE.BoxGeometry(w.sx, wallHeight, w.sz);
      const mesh = new THREE.Mesh(geo, wallMat);
      mesh.position.set(w.cx, wallHeight * 0.5 - 0.5, w.cz);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.group.add(mesh);

      const capGeo = new THREE.BoxGeometry(w.sx + 0.25, 0.22, w.sz + 0.25);
      const capMesh = new THREE.Mesh(capGeo, capMat);
      capMesh.position.set(w.cx, wallHeight - 0.4, w.cz);
      capMesh.receiveShadow = true;
      this.group.add(capMesh);

      this.disposables.push(geo, capGeo);

      const col = this.physics.createStaticBox(
        { x: w.cx, y: wallHeight * 0.5 - 0.3, z: w.cz },
        { x: w.sx * 0.5, y: wallHeight * 0.5 + 0.4, z: w.sz * 0.5 },
        {
          collisionGroups: CollisionGroups.WORLD,
          entityType: 'world',
          entityId: w.id,
          subType: 'boundary',
          friction: 0.4,
        },
      );
      this.trackStaticCollider(col);
    }
  }

  // ---------------------------------------------------------------------------
  // Asphalt Roads, Lane Dividers, Stop Lines & Zebra Crosswalks
  // ---------------------------------------------------------------------------

  private buildRoadsAndMarkings(): void {
    const roadTex = this.createAsphaltTexture();
    const roadMat = new THREE.MeshStandardMaterial({
      map: roadTex,
      roughness: 0.88,
      metalness: 0.05,
    });
    this.disposables.push(roadTex, roadMat);

    const centers = this.layout.roadCenters;
    const rw = this.layout.roadWidth;
    const halfW = this.layout.roadHalfWidth;
    const roadY = 0.01;

    // 16 intersection squares (no overlap with mid-block road spans -> zero z-fighting)
    const interGeo = new THREE.PlaneGeometry(rw, rw);
    interGeo.rotateX(-Math.PI / 2);
    const interInst = new THREE.InstancedMesh(interGeo, roadMat, this.layout.intersections.length);
    interInst.receiveShadow = true;
    interInst.frustumCulled = false;

    this.layout.intersections.forEach((inter, idx) => {
      this.tmpDummy.position.set(inter.x, roadY, inter.z);
      this.tmpDummy.rotation.set(0, 0, 0);
      this.tmpDummy.scale.set(1, 1, 1);
      this.tmpDummy.updateMatrix();
      interInst.setMatrixAt(idx, this.tmpDummy.matrix);
    });
    interInst.instanceMatrix.needsUpdate = true;
    this.group.add(interInst);
    this.disposables.push(interGeo);

    // 24 mid-block asphalt road segments (length = 44 - 10 = 34m)
    const spanLen = centers[1] - centers[0] - rw; // 34m
    const spanGeo = new THREE.PlaneGeometry(rw, spanLen);
    spanGeo.rotateX(-Math.PI / 2);
    const spanCount = centers.length * (centers.length - 1) * 2;
    const spanInst = new THREE.InstancedMesh(spanGeo, roadMat, spanCount);
    spanInst.receiveShadow = true;
    spanInst.frustumCulled = false;

    let spanIdx = 0;
    for (let i = 0; i < centers.length; i++) {
      const roadCoord = centers[i];
      for (let seg = 0; seg < centers.length - 1; seg++) {
        const mid = (centers[seg] + centers[seg + 1]) * 0.5;

        // NS span
        this.tmpDummy.position.set(roadCoord, roadY, mid);
        this.tmpDummy.rotation.set(0, 0, 0);
        this.tmpDummy.scale.set(1, 1, 1);
        this.tmpDummy.updateMatrix();
        spanInst.setMatrixAt(spanIdx++, this.tmpDummy.matrix);

        // EW span
        this.tmpDummy.position.set(mid, roadY, roadCoord);
        this.tmpDummy.rotation.set(0, Math.PI / 2, 0);
        this.tmpDummy.scale.set(1, 1, 1);
        this.tmpDummy.updateMatrix();
        spanInst.setMatrixAt(spanIdx++, this.tmpDummy.matrix);
      }
    }
    spanInst.instanceMatrix.needsUpdate = true;
    this.group.add(spanInst);
    this.disposables.push(spanGeo);

    // Road markings at y = 0.016
    const markY = 0.016;
    const yellowMat = new THREE.MeshBasicMaterial({ color: '#f4b41a' });
    const whiteMat = new THREE.MeshBasicMaterial({ color: '#f1f5f9' });
    this.disposables.push(yellowMat, whiteMat);

    // Double yellow center divider lines along the 24 road spans (stop at stopLineOffset = 8.5)
    const lineLen = centers[1] - centers[0] - this.layout.stopLineOffset * 2; // 27m
    const yellowGeo = new THREE.PlaneGeometry(0.14, lineLen);
    yellowGeo.rotateX(-Math.PI / 2);
    const yellowInst = new THREE.InstancedMesh(yellowGeo, yellowMat, spanCount * 2);
    yellowInst.frustumCulled = false;

    const lineGap = 0.17;
    let yIdx = 0;
    for (let i = 0; i < centers.length; i++) {
      const roadCoord = centers[i];
      for (let seg = 0; seg < centers.length - 1; seg++) {
        const mid = (centers[seg] + centers[seg + 1]) * 0.5;

        for (const offsetSign of [-1, 1]) {
          // NS double line
          this.tmpDummy.position.set(roadCoord + offsetSign * lineGap, markY, mid);
          this.tmpDummy.rotation.set(0, 0, 0);
          this.tmpDummy.scale.set(1, 1, 1);
          this.tmpDummy.updateMatrix();
          yellowInst.setMatrixAt(yIdx++, this.tmpDummy.matrix);

          // EW double line
          this.tmpDummy.position.set(mid, markY, roadCoord + offsetSign * lineGap);
          this.tmpDummy.rotation.set(0, Math.PI / 2, 0);
          this.tmpDummy.scale.set(1, 1, 1);
          this.tmpDummy.updateMatrix();
          yellowInst.setMatrixAt(yIdx++, this.tmpDummy.matrix);
        }
      }
    }
    yellowInst.instanceMatrix.needsUpdate = true;
    this.group.add(yellowInst);
    this.disposables.push(yellowGeo);

    // Subtle white road-edge stripes along sidewalks (inside the 10m road at +-4.65m)
    const edgeGeo = new THREE.PlaneGeometry(0.12, spanLen);
    edgeGeo.rotateX(-Math.PI / 2);
    const edgeInst = new THREE.InstancedMesh(edgeGeo, whiteMat, spanCount * 2);
    edgeInst.frustumCulled = false;
    let eIdx = 0;
    const edgeOff = halfW - 0.35;
    for (let i = 0; i < centers.length; i++) {
      const roadCoord = centers[i];
      for (let seg = 0; seg < centers.length - 1; seg++) {
        const mid = (centers[seg] + centers[seg + 1]) * 0.5;
        for (const s of [-1, 1]) {
          this.tmpDummy.position.set(roadCoord + s * edgeOff, markY, mid);
          this.tmpDummy.rotation.set(0, 0, 0);
          this.tmpDummy.scale.set(1, 1, 1);
          this.tmpDummy.updateMatrix();
          edgeInst.setMatrixAt(eIdx++, this.tmpDummy.matrix);

          this.tmpDummy.position.set(mid, markY, roadCoord + s * edgeOff);
          this.tmpDummy.rotation.set(0, Math.PI / 2, 0);
          this.tmpDummy.scale.set(1, 1, 1);
          this.tmpDummy.updateMatrix();
          edgeInst.setMatrixAt(eIdx++, this.tmpDummy.matrix);
        }
      }
    }
    edgeInst.instanceMatrix.needsUpdate = true;
    this.group.add(edgeInst);
    this.disposables.push(edgeGeo);

    // Stop lines at every incoming RoadNode ('entry')
    const entryNodes = this.layout.roadNodes.filter((n) => n.kind === 'entry');
    const stopGeo = new THREE.PlaneGeometry(4.2, 0.38);
    stopGeo.rotateX(-Math.PI / 2);
    const stopInst = new THREE.InstancedMesh(stopGeo, whiteMat, entryNodes.length);
    stopInst.frustumCulled = false;

    entryNodes.forEach((node, idx) => {
      this.tmpDummy.position.set(node.x, markY, node.z);
      this.tmpDummy.rotation.set(0, node.yaw, 0);
      this.tmpDummy.scale.set(1, 1, 1);
      this.tmpDummy.updateMatrix();
      stopInst.setMatrixAt(idx, this.tmpDummy.matrix);
    });
    stopInst.instanceMatrix.needsUpdate = true;
    this.group.add(stopInst);
    this.disposables.push(stopGeo);

    // Zebra crosswalk stripes for every CrosswalkDef
    const allCrosswalks = this.layout.intersections.flatMap((inter) => inter.crosswalks);
    const stripesPerCw = 8;
    const stripeGeo = new THREE.PlaneGeometry(0.48, 2.35);
    stripeGeo.rotateX(-Math.PI / 2);
    const cwInst = new THREE.InstancedMesh(
      stripeGeo,
      whiteMat,
      allCrosswalks.length * stripesPerCw,
    );
    cwInst.frustumCulled = false;

    let cwIdx = 0;
    for (const cw of allCrosswalks) {
      const span = cw.length - 0.8;
      const step = span / (stripesPerCw - 1);
      const startOff = -span * 0.5;
      const rotY = cw.crossAxis === 'EW' ? 0 : Math.PI / 2;

      for (let s = 0; s < stripesPerCw; s++) {
        const offset = startOff + s * step;
        const x = cw.crossAxis === 'EW' ? cw.center.x + offset : cw.center.x;
        const z = cw.crossAxis === 'NS' ? cw.center.z + offset : cw.center.z;
        this.tmpDummy.position.set(x, markY, z);
        this.tmpDummy.rotation.set(0, rotY, 0);
        this.tmpDummy.scale.set(1, 1, 1);
        this.tmpDummy.updateMatrix();
        cwInst.setMatrixAt(cwIdx++, this.tmpDummy.matrix);
      }
    }
    cwInst.instanceMatrix.needsUpdate = true;
    this.group.add(cwInst);
    this.disposables.push(stripeGeo);
  }

  // ---------------------------------------------------------------------------
  // Raised Sidewalks, Curbs & Outer Ground Aprons
  // ---------------------------------------------------------------------------

  private buildSidewalksAndAprons(): void {
    const swHeight = this.layout.sidewalkHeight;
    const concreteTex = this.createSidewalkTexture();
    const concreteMat = new THREE.MeshStandardMaterial({
      map: concreteTex,
      roughness: 0.85,
      metalness: 0.04,
    });
    const curbMat = new THREE.MeshStandardMaterial({
      color: '#9aa3ae',
      roughness: 0.8,
      metalness: 0.06,
    });
    const outerApronMat = new THREE.MeshStandardMaterial({
      color: '#5a6672',
      roughness: 0.9,
      metalness: 0.04,
    });
    this.disposables.push(concreteTex, concreteMat, curbMat, outerApronMat);

    // Interior 9 blocks: full sidewalkRect slab + collider (top at y = sidewalkHeight)
    for (const block of this.layout.blocks) {
      const r = block.sidewalkRect;
      const w = r.maxX - r.minX;
      const d = r.maxZ - r.minZ;
      const cx = (r.minX + r.maxX) * 0.5;
      const cz = (r.minZ + r.maxZ) * 0.5;

      const geo = new THREE.BoxGeometry(w, swHeight, d);
      this.scaleBoxTopUV(geo, w / 3, d / 3);
      const mesh = new THREE.Mesh(geo, [
        curbMat,
        curbMat,
        concreteMat,
        curbMat,
        curbMat,
        curbMat,
      ]);
      mesh.position.set(cx, swHeight * 0.5, cz);
      mesh.receiveShadow = true;
      this.group.add(mesh);
      this.disposables.push(geo);

      const col = this.physics.createStaticBox(
        { x: cx, y: swHeight * 0.5, z: cz },
        { x: w * 0.5, y: swHeight * 0.5, z: d * 0.5 },
        {
          collisionGroups: CollisionGroups.WORLD,
          entityType: 'world',
          entityId: `${block.id}_sidewalk`,
          subType: 'sidewalk',
          friction: 0.85,
        },
      );
      this.trackStaticCollider(col);
    }

    // Outer 4m promenade sidewalks surrounding the outer road loop (-75..75)
    this.layout.outerSidewalkRects.forEach((r, idx) => {
      const w = r.maxX - r.minX;
      const d = r.maxZ - r.minZ;
      const cx = (r.minX + r.maxX) * 0.5;
      const cz = (r.minZ + r.maxZ) * 0.5;

      const geo = new THREE.BoxGeometry(w, swHeight, d);
      this.scaleBoxTopUV(geo, w / 3, d / 3);
      const mesh = new THREE.Mesh(geo, [
        curbMat,
        curbMat,
        concreteMat,
        curbMat,
        curbMat,
        curbMat,
      ]);
      mesh.position.set(cx, swHeight * 0.5, cz);
      mesh.receiveShadow = true;
      this.group.add(mesh);
      this.disposables.push(geo);

      const col = this.physics.createStaticBox(
        { x: cx, y: swHeight * 0.5, z: cz },
        { x: w * 0.5, y: swHeight * 0.5, z: d * 0.5 },
        {
          collisionGroups: CollisionGroups.WORLD,
          entityType: 'world',
          entityId: `outer_sidewalk_${idx}`,
          subType: 'sidewalk',
          friction: 0.85,
        },
      );
      this.trackStaticCollider(col);
    });

    // Raised outer rim pads (+-75 to +-97) so outer-rim buildings sit flush at y = sidewalkHeight
    const outerPads: Array<{ id: string; minX: number; maxX: number; minZ: number; maxZ: number }> = [
      { id: 'outer_pad_n', minX: -97, maxX: 97, minZ: -97, maxZ: -75 },
      { id: 'outer_pad_s', minX: -97, maxX: 97, minZ: 75, maxZ: 97 },
      { id: 'outer_pad_w', minX: -97, maxX: -75, minZ: -75, maxZ: 75 },
      { id: 'outer_pad_e', minX: 75, maxX: 97, minZ: -75, maxZ: 75 },
    ];
    for (const pad of outerPads) {
      const w = pad.maxX - pad.minX;
      const d = pad.maxZ - pad.minZ;
      const cx = (pad.minX + pad.maxX) * 0.5;
      const cz = (pad.minZ + pad.maxZ) * 0.5;

      const geo = new THREE.BoxGeometry(w, swHeight, d);
      const mesh = new THREE.Mesh(geo, outerApronMat);
      mesh.position.set(cx, swHeight * 0.5, cz);
      mesh.receiveShadow = true;
      this.group.add(mesh);
      this.disposables.push(geo);

      const col = this.physics.createStaticBox(
        { x: cx, y: swHeight * 0.5, z: cz },
        { x: w * 0.5, y: swHeight * 0.5, z: d * 0.5 },
        {
          collisionGroups: CollisionGroups.WORLD,
          entityType: 'world',
          entityId: pad.id,
          subType: 'sidewalk',
          friction: 0.85,
        },
      );
      this.trackStaticCollider(col);
    }
  }

  // ---------------------------------------------------------------------------
  // Central Park: Lush Grass, Walkways, Fountain, Trees & Benches
  // ---------------------------------------------------------------------------

  private buildPark(): void {
    const park = this.layout.park;
    const baseY = this.layout.sidewalkHeight;
    const w = park.rect.maxX - park.rect.minX;
    const d = park.rect.maxZ - park.rect.minZ;
    const cx = (park.rect.minX + park.rect.maxX) * 0.5;
    const cz = (park.rect.minZ + park.rect.maxZ) * 0.5;

    // Grass lawn
    const grassTex = this.createParkGrassTexture();
    grassTex.repeat.set(4, 4);
    const grassMat = new THREE.MeshStandardMaterial({
      map: grassTex,
      roughness: 0.92,
      metalness: 0.02,
    });
    const grassGeo = new THREE.PlaneGeometry(w, d);
    grassGeo.rotateX(-Math.PI / 2);
    const grassMesh = new THREE.Mesh(grassGeo, grassMat);
    grassMesh.position.set(cx, baseY + 0.004, cz);
    grassMesh.receiveShadow = true;
    this.group.add(grassMesh);
    this.disposables.push(grassTex, grassMat, grassGeo);

    // Stone cross walkways & central circular plaza
    const plazaMat = new THREE.MeshStandardMaterial({
      color: '#d4cdc0',
      roughness: 0.82,
      metalness: 0.05,
    });
    const pathNSGeo = new THREE.PlaneGeometry(3.2, d);
    pathNSGeo.rotateX(-Math.PI / 2);
    const pathNS = new THREE.Mesh(pathNSGeo, plazaMat);
    pathNS.position.set(cx, baseY + 0.008, cz);
    pathNS.receiveShadow = true;
    this.group.add(pathNS);

    const pathEWGeo = new THREE.PlaneGeometry(w, 3.2);
    pathEWGeo.rotateX(-Math.PI / 2);
    const pathEW = new THREE.Mesh(pathEWGeo, plazaMat);
    pathEW.position.set(cx, baseY + 0.009, cz);
    pathEW.receiveShadow = true;
    this.group.add(pathEW);

    const plazaCircleGeo = new THREE.CircleGeometry(6.3, 32);
    plazaCircleGeo.rotateX(-Math.PI / 2);
    const plazaCircle = new THREE.Mesh(plazaCircleGeo, plazaMat);
    plazaCircle.position.set(park.fountainPos.x, baseY + 0.011, park.fountainPos.z);
    plazaCircle.receiveShadow = true;
    this.group.add(plazaCircle);
    this.disposables.push(plazaMat, pathNSGeo, pathEWGeo, plazaCircleGeo);

    // Central fountain & monument
    this.buildParkFountain(park.fountainPos, park.fountainRadius);

    // Instanced park trees
    this.buildParkTrees(park.trees);

    // Park benches
    this.buildParkBenches(park.benches);
  }

  private buildParkFountain(pos: Vec3, radius: number): void {
    const stoneMat = new THREE.MeshStandardMaterial({
      color: '#cfd5dd',
      roughness: 0.72,
      metalness: 0.08,
    });
    const stoneTrimMat = new THREE.MeshStandardMaterial({
      color: '#9aa4b2',
      roughness: 0.68,
      metalness: 0.12,
    });
    const goldMat = new THREE.MeshStandardMaterial({
      color: '#f5b700',
      roughness: 0.25,
      metalness: 0.78,
    });
    const waterMat = new THREE.MeshStandardMaterial({
      color: '#38bdf8',
      emissive: '#0284c7',
      emissiveIntensity: 0.25,
      roughness: 0.15,
      metalness: 0.2,
      transparent: true,
      opacity: 0.86,
    });
    this.disposables.push(stoneMat, stoneTrimMat, goldMat, waterMat);

    const fGroup = new THREE.Group();
    fGroup.position.set(pos.x, pos.y, pos.z);

    // Outer raised rim wall (hollow look via wide outer cylinder + inner recessed water disc)
    const outerGeo = new THREE.CylinderGeometry(radius, radius + 0.12, 0.56, 20);
    const outerMesh = new THREE.Mesh(outerGeo, stoneMat);
    outerMesh.position.y = 0.28;
    outerMesh.castShadow = true;
    outerMesh.receiveShadow = true;
    fGroup.add(outerMesh);

    const lipGeo = new THREE.TorusGeometry(radius - 0.08, 0.16, 10, 24);
    lipGeo.rotateX(Math.PI / 2);
    const lipMesh = new THREE.Mesh(lipGeo, stoneTrimMat);
    lipMesh.position.y = 0.56;
    lipMesh.castShadow = true;
    fGroup.add(lipMesh);

    // Water basin surface
    const waterGeo = new THREE.CircleGeometry(radius - 0.18, 24);
    waterGeo.rotateX(-Math.PI / 2);
    const waterMesh = new THREE.Mesh(waterGeo, waterMat);
    waterMesh.position.y = 0.48;
    fGroup.add(waterMesh);
    this.fountainWaterMesh = waterMesh;

    // Tiered central monument pedestal
    const tier1Geo = new THREE.CylinderGeometry(0.85, 1.05, 0.95, 14);
    const tier1 = new THREE.Mesh(tier1Geo, stoneTrimMat);
    tier1.position.y = 0.72;
    tier1.castShadow = true;
    fGroup.add(tier1);

    const bowlGeo = new THREE.CylinderGeometry(1.35, 0.55, 0.35, 16);
    const bowl = new THREE.Mesh(bowlGeo, stoneMat);
    bowl.position.y = 1.25;
    bowl.castShadow = true;
    fGroup.add(bowl);

    const spireGeo = new THREE.CylinderGeometry(0.24, 0.42, 1.25, 12);
    const spire = new THREE.Mesh(spireGeo, stoneTrimMat);
    spire.position.y = 1.95;
    spire.castShadow = true;
    fGroup.add(spire);

    const orbGeo = new THREE.OctahedronGeometry(0.38, 1);
    const orb = new THREE.Mesh(orbGeo, goldMat);
    orb.position.y = 2.82;
    orb.castShadow = true;
    fGroup.add(orb);

    this.group.add(fGroup);
    this.disposables.push(outerGeo, lipGeo, waterGeo, tier1Geo, bowlGeo, spireGeo, orbGeo);

    // Animated fountain water droplets (InstancedMesh)
    const dropletCount = 40;
    const dropGeo = new THREE.SphereGeometry(0.08, 6, 5);
    const dropMat = new THREE.MeshBasicMaterial({
      color: '#bae6fd',
      transparent: true,
      opacity: 0.85,
    });
    const dropsInst = new THREE.InstancedMesh(dropGeo, dropMat, dropletCount);
    dropsInst.frustumCulled = false;
    this.group.add(dropsInst);
    this.fountainDropletsMesh = dropsInst;
    this.disposables.push(dropGeo, dropMat);

    this.fountainDroplets.length = 0;
    for (let i = 0; i < dropletCount; i++) {
      this.fountainDroplets.push({
        angle: (i / dropletCount) * Math.PI * 2 + (i % 5) * 0.17,
        phase: (i / dropletCount) % 1,
        speed: 0.62 + (i % 4) * 0.11,
        radialSpeed: 1.05 + (i % 3) * 0.35,
        peakHeight: 1.35 + (i % 5) * 0.18,
        size: 0.75 + (i % 3) * 0.28,
      });
    }

    // Physics static cylinder collider matching fountain basin
    const fCol = this.physics.createStaticCylinder(
      { x: pos.x, y: pos.y + 0.55, z: pos.z },
      0.55,
      radius - 0.05,
      {
        collisionGroups: CollisionGroups.WORLD,
        entityType: 'world',
        entityId: 'park_fountain',
        subType: 'fountain',
        friction: 0.6,
      },
    );
    this.trackStaticCollider(fCol);
  }

  private buildParkTrees(trees: Vec3[]): void {
    if (trees.length === 0) return;

    const trunkGeo = new THREE.CylinderGeometry(0.2, 0.3, 2.3, 8);
    const trunkMat = new THREE.MeshStandardMaterial({
      color: '#6e472b',
      roughness: 0.9,
      metalness: 0.02,
    });
    const canopyLowGeo = new THREE.IcosahedronGeometry(1.45, 1);
    const canopyLowMat = new THREE.MeshStandardMaterial({
      color: '#2d8a4e',
      roughness: 0.82,
      metalness: 0.03,
    });
    const canopyTopGeo = new THREE.IcosahedronGeometry(1.08, 1);
    const canopyTopMat = new THREE.MeshStandardMaterial({
      color: '#43aa5c',
      roughness: 0.8,
      metalness: 0.03,
    });

    const trunkInst = new THREE.InstancedMesh(trunkGeo, trunkMat, trees.length);
    const lowInst = new THREE.InstancedMesh(canopyLowGeo, canopyLowMat, trees.length);
    const topInst = new THREE.InstancedMesh(canopyTopGeo, canopyTopMat, trees.length);

    trunkInst.castShadow = true;
    trunkInst.receiveShadow = true;
    lowInst.castShadow = true;
    lowInst.receiveShadow = true;
    topInst.castShadow = true;
    topInst.receiveShadow = true;
    trunkInst.frustumCulled = false;
    lowInst.frustumCulled = false;
    topInst.frustumCulled = false;

    trees.forEach((t, idx) => {
      const scale = 0.92 + ((idx * 37) % 10) * 0.022;
      const rot = idx * 1.13;

      this.tmpDummy.position.set(t.x, t.y + 1.15 * scale, t.z);
      this.tmpDummy.rotation.set(0, rot, 0);
      this.tmpDummy.scale.set(scale, scale, scale);
      this.tmpDummy.updateMatrix();
      trunkInst.setMatrixAt(idx, this.tmpDummy.matrix);

      this.tmpDummy.position.set(t.x, t.y + 2.65 * scale, t.z);
      this.tmpDummy.rotation.set(0.1, rot, 0.08);
      this.tmpDummy.scale.set(scale, scale * 0.92, scale);
      this.tmpDummy.updateMatrix();
      lowInst.setMatrixAt(idx, this.tmpDummy.matrix);

      this.tmpDummy.position.set(t.x + 0.12, t.y + 3.65 * scale, t.z - 0.1);
      this.tmpDummy.rotation.set(-0.08, rot + 0.7, 0.1);
      this.tmpDummy.scale.set(scale, scale * 0.95, scale);
      this.tmpDummy.updateMatrix();
      topInst.setMatrixAt(idx, this.tmpDummy.matrix);

      const tCol = this.physics.createStaticCylinder(
        { x: t.x, y: t.y + 1.4, z: t.z },
        1.4,
        0.34,
        {
          collisionGroups: CollisionGroups.WORLD,
          entityType: 'world',
          entityId: `park_tree_${idx}`,
          subType: 'tree',
        },
      );
      this.trackStaticCollider(tCol);
    });

    trunkInst.instanceMatrix.needsUpdate = true;
    lowInst.instanceMatrix.needsUpdate = true;
    topInst.instanceMatrix.needsUpdate = true;

    this.group.add(trunkInst, lowInst, topInst);
    this.disposables.push(
      trunkGeo,
      trunkMat,
      canopyLowGeo,
      canopyLowMat,
      canopyTopGeo,
      canopyTopMat,
    );
  }

  private buildParkBenches(benches: Array<{ position: Vec3; yaw: number }>): void {
    if (benches.length === 0) return;

    const woodMat = new THREE.MeshStandardMaterial({
      color: '#a16236',
      roughness: 0.78,
      metalness: 0.05,
    });
    const ironMat = new THREE.MeshStandardMaterial({
      color: '#1e293b',
      roughness: 0.55,
      metalness: 0.5,
    });
    const seatGeo = new THREE.BoxGeometry(1.75, 0.08, 0.52);
    const backGeo = new THREE.BoxGeometry(1.75, 0.42, 0.08);
    const legGeo = new THREE.BoxGeometry(0.1, 0.45, 0.5);

    const seatInst = new THREE.InstancedMesh(seatGeo, woodMat, benches.length);
    const backInst = new THREE.InstancedMesh(backGeo, woodMat, benches.length);
    const legInst = new THREE.InstancedMesh(legGeo, ironMat, benches.length * 2);

    seatInst.castShadow = true;
    seatInst.receiveShadow = true;
    backInst.castShadow = true;
    legInst.castShadow = true;
    seatInst.frustumCulled = false;
    backInst.frustumCulled = false;
    legInst.frustumCulled = false;

    const localOffset = new THREE.Vector3();
    benches.forEach((b, idx) => {
      const cos = Math.cos(b.yaw);
      const sin = Math.sin(b.yaw);

      // Seat
      this.tmpDummy.position.set(b.position.x, b.position.y + 0.44, b.position.z);
      this.tmpDummy.rotation.set(0, b.yaw, 0);
      this.tmpDummy.scale.set(1, 1, 1);
      this.tmpDummy.updateMatrix();
      seatInst.setMatrixAt(idx, this.tmpDummy.matrix);

      // Backrest offset slightly toward local -Z
      localOffset.set(0, 0.7, -0.22);
      this.tmpDummy.position.set(
        b.position.x + localOffset.x * cos + localOffset.z * sin,
        b.position.y + localOffset.y,
        b.position.z - localOffset.x * sin + localOffset.z * cos,
      );
      this.tmpDummy.rotation.set(-0.15, b.yaw, 0);
      this.tmpDummy.updateMatrix();
      backInst.setMatrixAt(idx, this.tmpDummy.matrix);

      // Left & Right iron legs
      for (let side = 0; side < 2; side++) {
        const lx = side === 0 ? -0.72 : 0.72;
        this.tmpDummy.position.set(
          b.position.x + lx * cos,
          b.position.y + 0.225,
          b.position.z - lx * sin,
        );
        this.tmpDummy.rotation.set(0, b.yaw, 0);
        this.tmpDummy.updateMatrix();
        legInst.setMatrixAt(idx * 2 + side, this.tmpDummy.matrix);
      }

      const bCol = this.physics.createStaticBox(
        { x: b.position.x, y: b.position.y + 0.38, z: b.position.z },
        { x: 0.9, y: 0.38, z: 0.32 },
        {
          rotationY: b.yaw,
          collisionGroups: CollisionGroups.WORLD,
          entityType: 'world',
          entityId: `park_bench_${idx}`,
          subType: 'bench',
        },
      );
      this.trackStaticCollider(bCol);
    });

    seatInst.instanceMatrix.needsUpdate = true;
    backInst.instanceMatrix.needsUpdate = true;
    legInst.instanceMatrix.needsUpdate = true;

    this.group.add(seatInst, backInst, legInst);
    this.disposables.push(woodMat, ironMat, seatGeo, backGeo, legGeo);
  }

  // ---------------------------------------------------------------------------
  // Stylized Buildings, Shopfronts, Roof Details & Static Colliders
  // ---------------------------------------------------------------------------

  private buildBuildings(): void {
    const acUnits: Array<{ x: number; y: number; z: number; yaw: number; scale: number }> = [];
    const antennas: Array<{ x: number; y: number; z: number; height: number; phase: number }> = [];
    const awnings: Array<{
      x: number;
      y: number;
      z: number;
      w: number;
      d: number;
      yaw: number;
      color: THREE.Color;
    }> = [];
    const shopGlowPanels: Array<{
      x: number;
      y: number;
      z: number;
      w: number;
      yaw: number;
      color: THREE.Color;
    }> = [];
    const parapetBoxes: Array<{
      x: number;
      y: number;
      z: number;
      sx: number;
      sy: number;
      sz: number;
    }> = [];

    const helipadTex = this.createHelipadTexture();
    const helipadMat = new THREE.MeshStandardMaterial({
      map: helipadTex,
      roughness: 0.78,
      metalness: 0.1,
    });
    const precinctSignTex = this.createPrecinctSignTexture();
    const precinctSignMat = new THREE.MeshStandardMaterial({
      map: precinctSignTex,
      emissive: '#38bdf8',
      emissiveMap: precinctSignTex,
      emissiveIntensity: 0.45,
      roughness: 0.4,
    });
    this.disposables.push(helipadTex, helipadMat, precinctSignTex, precinctSignMat);

    this.layout.buildings.forEach((b, idx) => {
      const mats = this.getBuildingMaterials(b);
      const geo = new THREE.BoxGeometry(b.size.x, b.size.y, b.size.z);
      this.applyArchitecturalSideUVs(geo, b.size.x, b.size.y, b.size.z);

      const mesh = new THREE.Mesh(geo, [
        mats.sideMat,
        mats.sideMat,
        mats.roofMat,
        mats.roofMat,
        mats.sideMat,
        mats.sideMat,
      ]);
      mesh.position.set(b.center.x, b.center.y, b.center.z);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.name = b.id;
      this.group.add(mesh);
      this.buildingMeshes.push(mesh);
      this.disposables.push(geo);

      // Physics static box collider matching exact footprint & height
      const col = this.physics.createStaticBox(
        b.center,
        { x: b.size.x * 0.5, y: b.size.y * 0.5, z: b.size.z * 0.5 },
        {
          collisionGroups: CollisionGroups.WORLD,
          entityType: 'world',
          entityId: b.id,
          subType: 'building',
          friction: 0.6,
        },
      );
      this.trackStaticCollider(col);

      const roofY = this.layout.sidewalkHeight + b.height;
      const groundY = this.layout.sidewalkHeight;

      // Stepped upper crown / penthouse tier on taller non-helipad towers
      if (b.height >= 19 && b.roofFeature !== 'helipad') {
        const crownH = Math.min(2.6, b.height * 0.12);
        const cw = b.size.x * 0.7;
        const cd = b.size.z * 0.7;
        const crownGeo = new THREE.BoxGeometry(cw, crownH, cd);
        this.applyArchitecturalSideUVs(crownGeo, cw, crownH, cd);
        const crownMesh = new THREE.Mesh(crownGeo, [
          mats.sideMat,
          mats.sideMat,
          mats.roofMat,
          mats.roofMat,
          mats.sideMat,
          mats.sideMat,
        ]);
        crownMesh.position.set(b.center.x, roofY + crownH * 0.5, b.center.z);
        crownMesh.castShadow = true;
        crownMesh.receiveShadow = true;
        this.group.add(crownMesh);
        this.disposables.push(crownGeo);
      }

      // Roof cornice trim & specific roof features
      const featureBaseY =
        b.height >= 19 && b.roofFeature !== 'helipad'
          ? roofY + Math.min(2.6, b.height * 0.12)
          : roofY;

      if (b.roofFeature === 'parapet' || b.roofFeature === 'ac') {
        const pH = 0.42;
        const pThick = 0.28;
        const halfX = b.size.x * 0.5;
        const halfZ = b.size.z * 0.5;
        parapetBoxes.push(
          { x: b.center.x, y: roofY + pH * 0.5, z: b.center.z - halfZ + pThick * 0.5, sx: b.size.x, sy: pH, sz: pThick },
          { x: b.center.x, y: roofY + pH * 0.5, z: b.center.z + halfZ - pThick * 0.5, sx: b.size.x, sy: pH, sz: pThick },
          { x: b.center.x - halfX + pThick * 0.5, y: roofY + pH * 0.5, z: b.center.z, sx: pThick, sy: pH, sz: b.size.z - pThick * 2 },
          { x: b.center.x + halfX - pThick * 0.5, y: roofY + pH * 0.5, z: b.center.z, sx: pThick, sy: pH, sz: b.size.z - pThick * 2 },
        );
      }

      if (b.roofFeature === 'ac') {
        acUnits.push({
          x: b.center.x - b.size.x * 0.18,
          y: roofY,
          z: b.center.z + b.size.z * 0.12,
          yaw: (idx % 2) * (Math.PI * 0.5),
          scale: 1.0,
        });
        if (b.size.x > 10 && b.size.z > 10) {
          acUnits.push({
            x: b.center.x + b.size.x * 0.2,
            y: roofY,
            z: b.center.z - b.size.z * 0.18,
            yaw: 0,
            scale: 0.8,
          });
        }
      } else if (b.roofFeature === 'antenna') {
        antennas.push({
          x: b.center.x + b.size.x * 0.15,
          y: featureBaseY,
          z: b.center.z - b.size.z * 0.12,
          height: 4.5 + (idx % 3) * 1.1,
          phase: idx * 0.9,
        });
      } else if (b.roofFeature === 'helipad') {
        const padSize = Math.min(b.size.x, b.size.z) * 0.68;
        const padGeo = new THREE.BoxGeometry(padSize, 0.14, padSize);
        const padMesh = new THREE.Mesh(padGeo, helipadMat);
        padMesh.position.set(b.center.x, roofY + 0.07, b.center.z);
        padMesh.receiveShadow = true;
        this.group.add(padMesh);
        this.disposables.push(padGeo);
      }

      // Ground-floor colorful shopfronts, awnings & precinct signage (non-outer-rim)
      if (!b.isOuterRim && (b.hasShopfront || b.style === 'civic_tower')) {
        const accent = new THREE.Color(b.accentColor);
        const winColor = new THREE.Color(b.windowColor);
        // Pick the side facing closest to the block perimeter (away from block center)
        const block = this.layout.blocks.find((blk) => blk.id === b.blockId);
        const blockCx = block ? (block.innerRect.minX + block.innerRect.maxX) * 0.5 : 0;
        const blockCz = block ? (block.innerRect.minZ + block.innerRect.maxZ) * 0.5 : 0;
        const dx = b.center.x - blockCx;
        const dz = b.center.z - blockCz;

        const faceEastWest = Math.abs(dx) >= Math.abs(dz);
        const faceSign = faceEastWest ? (dx >= 0 ? 1 : -1) : (dz >= 0 ? 1 : -1);

        if (b.hasShopfront) {
          const span = (faceEastWest ? b.size.z : b.size.x) * 0.72;
          const yaw = faceEastWest ? (faceSign > 0 ? Math.PI / 2 : -Math.PI / 2) : (faceSign > 0 ? 0 : Math.PI);
          const offX = faceEastWest ? faceSign * (b.size.x * 0.5 + 0.35) : 0;
          const offZ = faceEastWest ? 0 : faceSign * (b.size.z * 0.5 + 0.35);

          awnings.push({
            x: b.center.x + offX,
            y: groundY + 3.05,
            z: b.center.z + offZ,
            w: span,
            d: 0.75,
            yaw,
            color: accent,
          });

          const winOffX = faceEastWest ? faceSign * (b.size.x * 0.5 + 0.04) : 0;
          const winOffZ = faceEastWest ? 0 : faceSign * (b.size.z * 0.5 + 0.04);
          shopGlowPanels.push({
            x: b.center.x + winOffX,
            y: groundY + 1.45,
            z: b.center.z + winOffZ,
            w: span * 0.92,
            yaw,
            color: winColor,
          });
        }

        // Special Police Precinct illuminated facade banner on block_0_2_precinct
        if (b.id.includes('precinct')) {
          const signGeo = new THREE.PlaneGeometry(Math.min(11, b.size.x * 0.55), 1.8);
          const signMesh = new THREE.Mesh(signGeo, precinctSignMat);
          signMesh.position.set(b.center.x, groundY + 5.2, b.rect.minZ - 0.06);
          signMesh.rotation.y = Math.PI;
          this.group.add(signMesh);

          const signMeshFront = new THREE.Mesh(signGeo, precinctSignMat);
          signMeshFront.position.set(b.center.x, groundY + 5.2, b.rect.maxZ + 0.06);
          this.group.add(signMeshFront);

          const signMeshWest = new THREE.Mesh(signGeo, precinctSignMat);
          signMeshWest.position.set(b.rect.minX - 0.06, groundY + 5.2, b.center.z);
          signMeshWest.rotation.y = -Math.PI / 2;
          this.group.add(signMeshWest);
          this.disposables.push(signGeo);
        }
      }
    });

    // Instanced Parapet Walls
    if (parapetBoxes.length > 0) {
      const pGeo = new THREE.BoxGeometry(1, 1, 1);
      const pMat = new THREE.MeshStandardMaterial({
        color: '#64748b',
        roughness: 0.85,
        metalness: 0.08,
      });
      const pInst = new THREE.InstancedMesh(pGeo, pMat, parapetBoxes.length);
      pInst.castShadow = true;
      pInst.receiveShadow = true;
      pInst.frustumCulled = false;

      parapetBoxes.forEach((p, i) => {
        this.tmpDummy.position.set(p.x, p.y, p.z);
        this.tmpDummy.rotation.set(0, 0, 0);
        this.tmpDummy.scale.set(p.sx, p.sy, p.sz);
        this.tmpDummy.updateMatrix();
        pInst.setMatrixAt(i, this.tmpDummy.matrix);
      });
      pInst.instanceMatrix.needsUpdate = true;
      this.group.add(pInst);
      this.disposables.push(pGeo, pMat);
    }

    // Instanced Rooftop AC Units + Top Fans
    if (acUnits.length > 0) {
      const acBoxGeo = new THREE.BoxGeometry(1.7, 0.95, 1.35);
      const acBoxMat = new THREE.MeshStandardMaterial({
        color: '#94a3b8',
        roughness: 0.6,
        metalness: 0.35,
      });
      const fanGeo = new THREE.CylinderGeometry(0.42, 0.42, 0.14, 12);
      const fanMat = new THREE.MeshStandardMaterial({
        color: '#334155',
        roughness: 0.5,
        metalness: 0.45,
      });

      const acInst = new THREE.InstancedMesh(acBoxGeo, acBoxMat, acUnits.length);
      const fanInst = new THREE.InstancedMesh(fanGeo, fanMat, acUnits.length);
      acInst.castShadow = true;
      acInst.receiveShadow = true;
      acInst.frustumCulled = false;
      fanInst.frustumCulled = false;

      acUnits.forEach((u, i) => {
        this.tmpDummy.position.set(u.x, u.y + 0.475 * u.scale, u.z);
        this.tmpDummy.rotation.set(0, u.yaw, 0);
        this.tmpDummy.scale.setScalar(u.scale);
        this.tmpDummy.updateMatrix();
        acInst.setMatrixAt(i, this.tmpDummy.matrix);

        this.tmpDummy.position.set(u.x, u.y + 1.0 * u.scale, u.z);
        this.tmpDummy.updateMatrix();
        fanInst.setMatrixAt(i, this.tmpDummy.matrix);
      });
      acInst.instanceMatrix.needsUpdate = true;
      fanInst.instanceMatrix.needsUpdate = true;
      this.group.add(acInst, fanInst);
      this.disposables.push(acBoxGeo, acBoxMat, fanGeo, fanMat);
    }

    // Instanced Rooftop Antennas + Pulsing Aviation Beacons
    if (antennas.length > 0) {
      const mastGeo = new THREE.CylinderGeometry(0.05, 0.11, 1, 8);
      const mastMat = new THREE.MeshStandardMaterial({
        color: '#cbd5e1',
        roughness: 0.45,
        metalness: 0.65,
      });
      const mastInst = new THREE.InstancedMesh(mastGeo, mastMat, antennas.length);
      mastInst.castShadow = true;
      mastInst.frustumCulled = false;

      const beaconGeo = new THREE.SphereGeometry(0.16, 8, 6);
      this.disposables.push(mastGeo, mastMat, beaconGeo);

      antennas.forEach((a, i) => {
        this.tmpDummy.position.set(a.x, a.y + a.height * 0.5, a.z);
        this.tmpDummy.rotation.set(0, 0, 0);
        this.tmpDummy.scale.set(1, a.height, 1);
        this.tmpDummy.updateMatrix();
        mastInst.setMatrixAt(i, this.tmpDummy.matrix);

        const bMat = new THREE.MeshBasicMaterial({ color: '#ff2b2b' });
        const bMesh = new THREE.Mesh(beaconGeo, bMat);
        bMesh.position.set(a.x, a.y + a.height + 0.1, a.z);
        this.group.add(bMesh);
        this.disposables.push(bMat);
        this.beacons.push({ mesh: bMesh, material: bMat, phase: a.phase });
      });
      mastInst.instanceMatrix.needsUpdate = true;
      this.group.add(mastInst);
    }

    // Instanced Shopfront Awnings
    if (awnings.length > 0) {
      const awnGeo = new THREE.BoxGeometry(1, 0.22, 1);
      const awnMat = new THREE.MeshStandardMaterial({
        color: '#ffffff',
        roughness: 0.65,
        metalness: 0.08,
      });
      const awnInst = new THREE.InstancedMesh(awnGeo, awnMat, awnings.length);
      awnInst.castShadow = true;
      awnInst.receiveShadow = true;
      awnInst.frustumCulled = false;

      awnings.forEach((a, i) => {
        this.tmpDummy.position.set(a.x, a.y, a.z);
        this.tmpDummy.rotation.set(0, a.yaw, 0);
        this.tmpDummy.scale.set(a.w, 1, a.d);
        this.tmpDummy.updateMatrix();
        awnInst.setMatrixAt(i, this.tmpDummy.matrix);
        awnInst.setColorAt(i, a.color);
      });
      awnInst.instanceMatrix.needsUpdate = true;
      if (awnInst.instanceColor) awnInst.instanceColor.needsUpdate = true;
      this.group.add(awnInst);
      this.disposables.push(awnGeo, awnMat);
    }

    // Instanced Ground-Floor Glowing Storefront Windows
    if (shopGlowPanels.length > 0) {
      const panelGeo = new THREE.BoxGeometry(1, 2.15, 0.06);
      const panelMat = new THREE.MeshStandardMaterial({
        color: '#ffffff',
        emissive: '#ffd166',
        emissiveIntensity: 0.42,
        roughness: 0.2,
        metalness: 0.25,
      });
      const panelInst = new THREE.InstancedMesh(panelGeo, panelMat, shopGlowPanels.length);
      panelInst.frustumCulled = false;

      shopGlowPanels.forEach((p, i) => {
        this.tmpDummy.position.set(p.x, p.y, p.z);
        this.tmpDummy.rotation.set(0, p.yaw, 0);
        this.tmpDummy.scale.set(p.w, 1, 1);
        this.tmpDummy.updateMatrix();
        panelInst.setMatrixAt(i, this.tmpDummy.matrix);
        panelInst.setColorAt(i, p.color);
      });
      panelInst.instanceMatrix.needsUpdate = true;
      if (panelInst.instanceColor) panelInst.instanceColor.needsUpdate = true;
      this.group.add(panelInst);
      this.disposables.push(panelGeo, panelMat);
    }
  }

  // ---------------------------------------------------------------------------
  // Instanced Street Lamps (48 Poles)
  // ---------------------------------------------------------------------------

  private buildStreetLamps(): void {
    const lamps = this.layout.streetLamps;
    if (lamps.length === 0) return;

    const metalMat = new THREE.MeshStandardMaterial({
      color: '#252f3d',
      roughness: 0.45,
      metalness: 0.65,
    });
    const bulbMat = new THREE.MeshBasicMaterial({
      color: '#ffe8a3',
    });

    const baseGeo = new THREE.CylinderGeometry(0.14, 0.2, 0.42, 8);
    const poleGeo = new THREE.CylinderGeometry(0.065, 0.095, 4.35, 8);
    const armGeo = new THREE.BoxGeometry(0.09, 0.09, 1.2);
    const headGeo = new THREE.BoxGeometry(0.28, 0.1, 0.46);
    const bulbGeo = new THREE.BoxGeometry(0.22, 0.06, 0.36);

    const baseInst = new THREE.InstancedMesh(baseGeo, metalMat, lamps.length);
    const poleInst = new THREE.InstancedMesh(poleGeo, metalMat, lamps.length);
    const armInst = new THREE.InstancedMesh(armGeo, metalMat, lamps.length);
    const headInst = new THREE.InstancedMesh(headGeo, metalMat, lamps.length);
    const bulbInst = new THREE.InstancedMesh(bulbGeo, bulbMat, lamps.length);

    poleInst.castShadow = true;
    armInst.castShadow = true;
    baseInst.frustumCulled = false;
    poleInst.frustumCulled = false;
    armInst.frustumCulled = false;
    headInst.frustumCulled = false;
    bulbInst.frustumCulled = false;

    lamps.forEach((lamp, i) => {
      const p = lamp.position;
      const sin = Math.sin(lamp.yaw);
      const cos = Math.cos(lamp.yaw);

      this.tmpDummy.rotation.set(0, lamp.yaw, 0);
      this.tmpDummy.scale.set(1, 1, 1);

      this.tmpDummy.position.set(p.x, p.y + 0.21, p.z);
      this.tmpDummy.updateMatrix();
      baseInst.setMatrixAt(i, this.tmpDummy.matrix);

      this.tmpDummy.position.set(p.x, p.y + 2.35, p.z);
      this.tmpDummy.updateMatrix();
      poleInst.setMatrixAt(i, this.tmpDummy.matrix);

      // Arm extends along local +Z toward road
      this.tmpDummy.position.set(p.x + sin * 0.56, p.y + 4.46, p.z + cos * 0.56);
      this.tmpDummy.updateMatrix();
      armInst.setMatrixAt(i, this.tmpDummy.matrix);

      this.tmpDummy.position.set(p.x + sin * 1.12, p.y + 4.44, p.z + cos * 1.12);
      this.tmpDummy.updateMatrix();
      headInst.setMatrixAt(i, this.tmpDummy.matrix);

      this.tmpDummy.position.set(p.x + sin * 1.12, p.y + 4.38, p.z + cos * 1.12);
      this.tmpDummy.updateMatrix();
      bulbInst.setMatrixAt(i, this.tmpDummy.matrix);

      const col = this.physics.createStaticCylinder(
        { x: p.x, y: p.y + 2.2, z: p.z },
        2.2,
        0.1,
        {
          collisionGroups: CollisionGroups.WORLD,
          entityType: 'world',
          entityId: lamp.id,
          subType: 'lamp',
        },
      );
      this.trackStaticCollider(col);
    });

    baseInst.instanceMatrix.needsUpdate = true;
    poleInst.instanceMatrix.needsUpdate = true;
    armInst.instanceMatrix.needsUpdate = true;
    headInst.instanceMatrix.needsUpdate = true;
    bulbInst.instanceMatrix.needsUpdate = true;

    this.group.add(baseInst, poleInst, armInst, headInst, bulbInst);
    this.disposables.push(metalMat, bulbMat, baseGeo, poleGeo, armGeo, headGeo, bulbGeo);
  }

  // ---------------------------------------------------------------------------
  // Intersection Traffic Light Poles & Live Signal Lenses (64 Poles)
  // ---------------------------------------------------------------------------

  private buildTrafficLights(): void {
    const poles: TrafficLightPoleDef[] = this.layout.intersections.flatMap(
      (inter) => inter.trafficLights,
    );
    if (poles.length === 0) return;

    const poleMat = new THREE.MeshStandardMaterial({
      color: '#334155',
      roughness: 0.45,
      metalness: 0.65,
    });
    const housingMat = new THREE.MeshStandardMaterial({
      color: '#111827',
      roughness: 0.6,
      metalness: 0.35,
    });
    const lensMat = new THREE.MeshBasicMaterial({
      color: '#ffffff',
      toneMapped: false,
    });

    const mastGeo = new THREE.CylinderGeometry(0.08, 0.12, 5.1, 8);
    const armGeo = new THREE.BoxGeometry(3.4, 0.12, 0.12);
    const housingGeo = new THREE.BoxGeometry(0.42, 1.08, 0.34);
    const lensGeo = new THREE.CylinderGeometry(0.11, 0.11, 0.08, 12);
    lensGeo.rotateX(Math.PI / 2);

    const mastInst = new THREE.InstancedMesh(mastGeo, poleMat, poles.length);
    const armInst = new THREE.InstancedMesh(armGeo, poleMat, poles.length);
    const housingInst = new THREE.InstancedMesh(housingGeo, housingMat, poles.length);
    // 3 lenses (R, Y, G) x 2 faces (+Z and -Z) per pole = 6 instances per pole
    const lensInst = new THREE.InstancedMesh(lensGeo, lensMat, poles.length * 6);

    mastInst.castShadow = true;
    armInst.castShadow = true;
    housingInst.castShadow = true;
    mastInst.frustumCulled = false;
    armInst.frustumCulled = false;
    housingInst.frustumCulled = false;
    lensInst.frustumCulled = false;

    this.trafficPoleSignals.length = 0;

    // Local coordinates rotated by pole.yaw:
    // Local -X extends out over the road controlled by `pole.axis`.
    // Local +Z and -Z face oncoming & departing traffic along `pole.axis`.
    const toWorld = (pole: TrafficLightPoleDef, lx: number, ly: number, lz: number): Vec3 => {
      const sin = Math.sin(pole.yaw);
      const cos = Math.cos(pole.yaw);
      return {
        x: pole.position.x + lx * cos + lz * sin,
        y: pole.position.y + ly,
        z: pole.position.z - lx * sin + lz * cos,
      };
    };

    let lensIdx = 0;
    poles.forEach((pole, idx) => {
      this.tmpDummy.rotation.set(0, pole.yaw, 0);
      this.tmpDummy.scale.set(1, 1, 1);

      // Vertical mast
      const mastPos = toWorld(pole, 0, 2.55, 0);
      this.tmpDummy.position.set(mastPos.x, mastPos.y, mastPos.z);
      this.tmpDummy.updateMatrix();
      mastInst.setMatrixAt(idx, this.tmpDummy.matrix);

      // Horizontal cantilever arm toward local -X
      const armPos = toWorld(pole, -1.65, 4.95, 0);
      this.tmpDummy.position.set(armPos.x, armPos.y, armPos.z);
      this.tmpDummy.updateMatrix();
      armInst.setMatrixAt(idx, this.tmpDummy.matrix);

      // Signal housing suspended over the lane
      const headX = -2.45;
      const headY = 4.65;
      const headPos = toWorld(pole, headX, headY, 0);
      this.tmpDummy.position.set(headPos.x, headPos.y, headPos.z);
      this.tmpDummy.updateMatrix();
      housingInst.setMatrixAt(idx, this.tmpDummy.matrix);

      // 3 lenses on front (+Z) and back (-Z) faces
      const addLensPair = (lyOffset: number, defaultColor: THREE.Color): [number, number] => {
        const i0 = lensIdx++;
        const p0 = toWorld(pole, headX, headY + lyOffset, 0.16);
        this.tmpDummy.position.set(p0.x, p0.y, p0.z);
        this.tmpDummy.updateMatrix();
        lensInst.setMatrixAt(i0, this.tmpDummy.matrix);
        lensInst.setColorAt(i0, defaultColor);

        const i1 = lensIdx++;
        const p1 = toWorld(pole, headX, headY + lyOffset, -0.16);
        this.tmpDummy.position.set(p1.x, p1.y, p1.z);
        this.tmpDummy.updateMatrix();
        lensInst.setMatrixAt(i1, this.tmpDummy.matrix);
        lensInst.setColorAt(i1, defaultColor);

        return [i0, i1];
      };

      const redIndices = addLensPair(0.32, SIGNAL_COLORS_OFF.red);
      const yellowIndices = addLensPair(0.0, SIGNAL_COLORS_OFF.yellow);
      const greenIndices = addLensPair(-0.32, SIGNAL_COLORS_OFF.green);

      this.trafficPoleSignals.push({
        intersectionIndex: pole.intersectionIndex,
        axis: pole.axis,
        redIndices,
        yellowIndices,
        greenIndices,
      });

      // Thin static pole collider at sidewalk corner
      const col = this.physics.createStaticCylinder(
        { x: pole.position.x, y: pole.position.y + 2.3, z: pole.position.z },
        2.3,
        0.13,
        {
          collisionGroups: CollisionGroups.WORLD,
          entityType: 'world',
          entityId: pole.id,
          subType: 'traffic_light',
        },
      );
      this.trackStaticCollider(col);
    });

    mastInst.instanceMatrix.needsUpdate = true;
    armInst.instanceMatrix.needsUpdate = true;
    housingInst.instanceMatrix.needsUpdate = true;
    lensInst.instanceMatrix.needsUpdate = true;
    if (lensInst.instanceColor) lensInst.instanceColor.needsUpdate = true;

    this.signalLensMesh = lensInst;
    this.group.add(mastInst, armInst, housingInst, lensInst);
    this.disposables.push(poleMat, housingMat, lensMat, mastGeo, armGeo, housingGeo, lensGeo);
  }

  // ---------------------------------------------------------------------------
  // Per-Frame Visual Animations
  // ---------------------------------------------------------------------------

  private updateFountain(dt: number, simTimeSec: number): void {
    if (this.fountainWaterMesh) {
      this.fountainWaterMesh.position.y = 0.48 + Math.sin(simTimeSec * 2.6) * 0.014;
    }

    if (!this.fountainDropletsMesh || this.fountainDroplets.length === 0) return;
    const fPos = this.layout.park.fountainPos;
    const nozzleY = fPos.y + 2.65;

    for (let i = 0; i < this.fountainDroplets.length; i++) {
      const d = this.fountainDroplets[i];
      d.phase = (d.phase + dt * d.speed) % 1;
      const t = d.phase;
      // Parabolic arc from central spire outward into the basin
      const r = t * d.radialSpeed;
      const arcY = nozzleY + 4 * d.peakHeight * t * (1 - t) - t * 2.1;
      const x = fPos.x + Math.cos(d.angle) * r;
      const z = fPos.z + Math.sin(d.angle) * r;
      const scale = d.size * (0.45 + Math.sin(t * Math.PI) * 0.75);

      this.tmpDummy.position.set(x, Math.max(fPos.y + 0.48, arcY), z);
      this.tmpDummy.rotation.set(0, 0, 0);
      this.tmpDummy.scale.setScalar(scale);
      this.tmpDummy.updateMatrix();
      this.fountainDropletsMesh.setMatrixAt(i, this.tmpDummy.matrix);
    }
    this.fountainDropletsMesh.instanceMatrix.needsUpdate = true;
  }

  private updateBeacons(simTimeSec: number): void {
    for (const b of this.beacons) {
      const pulse = 0.5 + 0.5 * Math.sin(simTimeSec * 4.2 + b.phase);
      const bright = pulse > 0.45;
      b.material.color.setHex(bright ? 0xff2b2b : 0x450a0a);
      b.mesh.scale.setScalar(bright ? 1.15 : 0.75);
    }
  }

  // ---------------------------------------------------------------------------
  // Procedural Textures & Building Material Cache
  // ---------------------------------------------------------------------------

  private getBuildingMaterials(b: BuildingDef): BuildingMaterialEntry {
    const key = `${b.style}|${b.primaryColor}|${b.accentColor}|${b.windowColor}|${b.hasShopfront}`;
    const existing = this.buildingMatCache.get(key);
    if (existing) return existing;

    const { colorMap, emissiveMap } = this.createBuildingFacadeTextures(
      b.style,
      b.primaryColor,
      b.accentColor,
      b.windowColor,
    );

    const isGlass = b.style === 'modern_glass' || b.style === 'civic_tower';
    const sideMat = new THREE.MeshStandardMaterial({
      map: colorMap,
      emissive: '#ffffff',
      emissiveMap,
      emissiveIntensity: isGlass ? 0.55 : 0.48,
      roughness: isGlass ? 0.28 : 0.72,
      metalness: isGlass ? 0.35 : 0.08,
    });

    const roofMat = new THREE.MeshStandardMaterial({
      color: this.deriveRoofColor(b.style, b.primaryColor),
      roughness: 0.88,
      metalness: 0.06,
    });

    const entry = { sideMat, roofMat };
    this.buildingMatCache.set(key, entry);
    this.disposables.push(colorMap, emissiveMap, sideMat, roofMat);
    return entry;
  }

  private deriveRoofColor(style: BuildingStyle, primaryColor: string): string {
    if (style === 'brick_shop' || style === 'diner') return '#5c544e';
    if (style === 'modern_glass') return '#334155';
    if (style === 'civic_tower') return '#475569';
    const c = new THREE.Color(primaryColor).multiplyScalar(0.65);
    return `#${c.getHexString()}`;
  }

  private createBuildingFacadeTextures(
    style: BuildingStyle,
    primaryColor: string,
    accentColor: string,
    windowColor: string,
  ): { colorMap: THREE.CanvasTexture; emissiveMap: THREE.CanvasTexture } {
    const size = 256;
    const colorCanvas = document.createElement('canvas');
    colorCanvas.width = size;
    colorCanvas.height = size;
    const cCtx = colorCanvas.getContext('2d')!;

    const emissiveCanvas = document.createElement('canvas');
    emissiveCanvas.width = size;
    emissiveCanvas.height = size;
    const eCtx = emissiveCanvas.getContext('2d')!;

    // Base facade fill
    cCtx.fillStyle = primaryColor;
    cCtx.fillRect(0, 0, size, size);

    eCtx.fillStyle = '#000000';
    eCtx.fillRect(0, 0, size, size);

    // Subtle masonry or panel texture
    if (style === 'brick_shop' || style === 'apartment') {
      cCtx.fillStyle = 'rgba(0, 0, 0, 0.08)';
      for (let y = 0; y < size; y += 8) {
        cCtx.fillRect(0, y, size, 1);
      }
      cCtx.fillStyle = 'rgba(255, 255, 255, 0.05)';
      for (let y = 4; y < size; y += 16) {
        for (let x = ((y / 16) % 2) * 8; x < size; x += 16) {
          cCtx.fillRect(x, y, 7, 6);
        }
      }
    } else if (style === 'modern_glass' || style === 'civic_tower') {
      cCtx.fillStyle = 'rgba(15, 23, 42, 0.25)';
      for (let x = 0; x < size; x += 32) {
        cCtx.fillRect(x, 0, 3, size);
      }
      cCtx.fillStyle = accentColor;
      cCtx.globalAlpha = 0.22;
      for (let y = 0; y < size; y += 64) {
        cCtx.fillRect(0, y, size, 6);
      }
      cCtx.globalAlpha = 1;
    } else if (style === 'diner') {
      // Bold retro stripe
      cCtx.fillStyle = accentColor;
      cCtx.fillRect(0, 0, size, 14);
      cCtx.fillRect(0, 128, size, 14);
    }

    // Tileable 4x4 window grid per 256x256 unit (represents ~2.6m x 3.2m per cell)
    const cols = 4;
    const rows = 4;
    const cellW = size / cols;
    const cellH = size / rows;

    // Deterministic pseudo-random per window cell based on palette hash
    let seed = 17;
    for (let k = 0; k < primaryColor.length; k++) {
      seed = (seed * 31 + primaryColor.charCodeAt(k)) | 0;
    }

    for (let r = 0; r < rows; r++) {
      // Floor band trim
      cCtx.fillStyle = 'rgba(0, 0, 0, 0.16)';
      cCtx.fillRect(0, r * cellH, size, 5);

      for (let c = 0; c < cols; c++) {
        const wx = c * cellW + 10;
        const wy = r * cellH + 12;
        const ww = cellW - 20;
        const wh = cellH - 22;

        // Window frame
        cCtx.fillStyle = '#1e293b';
        cCtx.fillRect(wx - 2, wy - 2, ww + 4, wh + 4);

        const hash = Math.abs(Math.sin((r + 1) * 19.3 + (c + 1) * 47.7 + seed));
        const isLit = style === 'modern_glass' ? hash > 0.22 : hash > 0.34;

        if (isLit) {
          cCtx.fillStyle = windowColor;
          cCtx.fillRect(wx, wy, ww, wh);
          // Subtle glass highlight
          cCtx.fillStyle = 'rgba(255, 255, 255, 0.32)';
          cCtx.fillRect(wx + 2, wy + 2, ww * 0.35, wh - 4);

          eCtx.fillStyle = windowColor;
          eCtx.fillRect(wx, wy, ww, wh);
        } else {
          // Dark reflective unlit window
          cCtx.fillStyle = '#172536';
          cCtx.fillRect(wx, wy, ww, wh);
          cCtx.fillStyle = 'rgba(148, 163, 184, 0.18)';
          cCtx.fillRect(wx + 2, wy + 2, ww * 0.4, wh * 0.6);
        }

        // Window sill
        cCtx.fillStyle = accentColor;
        cCtx.fillRect(wx - 3, wy + wh + 1, ww + 6, 3);
      }
    }

    const colorMap = new THREE.CanvasTexture(colorCanvas);
    colorMap.wrapS = THREE.RepeatWrapping;
    colorMap.wrapT = THREE.RepeatWrapping;
    colorMap.colorSpace = THREE.SRGBColorSpace;
    colorMap.anisotropy = 4;

    const emissiveMap = new THREE.CanvasTexture(emissiveCanvas);
    emissiveMap.wrapS = THREE.RepeatWrapping;
    emissiveMap.wrapT = THREE.RepeatWrapping;
    emissiveMap.colorSpace = THREE.SRGBColorSpace;
    emissiveMap.anisotropy = 4;

    return { colorMap, emissiveMap };
  }

  /**
   * Scales UVs on the 4 side faces of a `BoxGeometry` proportionally to physical
   * building dimensions so windows keep uniform scale and never look stretched.
   * Face indices in Three.js BoxGeometry: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z.
   */
  private applyArchitecturalSideUVs(
    geo: THREE.BoxGeometry,
    width: number,
    height: number,
    depth: number,
  ): void {
    const uvAttr = geo.attributes.uv as THREE.BufferAttribute;
    const repeatY = Math.max(0.5, Math.round(height / 3.2) / 4);
    const repeatX = Math.max(0.5, Math.round(width / 2.6) / 4);
    const repeatZ = Math.max(0.5, Math.round(depth / 2.6) / 4);

    // Each face has 4 vertices (indices face*4 .. face*4+3)
    const setFaceRepeat = (faceIndex: number, rx: number, ry: number) => {
      const start = faceIndex * 4;
      for (let i = 0; i < 4; i++) {
        const u = uvAttr.getX(start + i);
        const v = uvAttr.getY(start + i);
        uvAttr.setXY(start + i, u * rx, v * ry);
      }
    };

    setFaceRepeat(0, repeatZ, repeatY); // +X side (depth x height)
    setFaceRepeat(1, repeatZ, repeatY); // -X side
    setFaceRepeat(4, repeatX, repeatY); // +Z side (width x height)
    setFaceRepeat(5, repeatX, repeatY); // -Z side
    uvAttr.needsUpdate = true;
  }

  private scaleBoxTopUV(geo: THREE.BoxGeometry, rx: number, rz: number): void {
    const uvAttr = geo.attributes.uv as THREE.BufferAttribute;
    const start = 2 * 4; // +Y top face
    for (let i = 0; i < 4; i++) {
      uvAttr.setXY(start + i, uvAttr.getX(start + i) * rx, uvAttr.getY(start + i) * rz);
    }
    uvAttr.needsUpdate = true;
  }

  private createAsphaltTexture(): THREE.CanvasTexture {
    const size = 256;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d')!;

    ctx.fillStyle = '#272c35';
    ctx.fillRect(0, 0, size, size);

    // Deterministic fine asphalt aggregate speckles
    let s = 1337;
    const rand = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };

    for (let i = 0; i < 3200; i++) {
      const x = rand() * size;
      const y = rand() * size;
      const shade = rand() > 0.5 ? 'rgba(255,255,255,0.055)' : 'rgba(0,0,0,0.14)';
      ctx.fillStyle = shade;
      ctx.fillRect(x, y, 2, 2);
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(1, 2);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    return tex;
  }

  private createSidewalkTexture(): THREE.CanvasTexture {
    const size = 256;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d')!;

    ctx.fillStyle = '#b9c0c8';
    ctx.fillRect(0, 0, size, size);

    // Subtle tile variations
    const tiles = 4;
    const step = size / tiles;
    for (let r = 0; r < tiles; r++) {
      for (let c = 0; c < tiles; c++) {
        const tint = (r + c) % 2 === 0 ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.03)';
        ctx.fillStyle = tint;
        ctx.fillRect(c * step + 2, r * step + 2, step - 4, step - 4);
      }
    }

    // Crisp sidewalk paving joint lines
    ctx.strokeStyle = 'rgba(71, 85, 105, 0.35)';
    ctx.lineWidth = 2;
    for (let i = 0; i <= tiles; i++) {
      const pos = i * step;
      ctx.beginPath();
      ctx.moveTo(pos, 0);
      ctx.lineTo(pos, size);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(0, pos);
      ctx.lineTo(size, pos);
      ctx.stroke();
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    return tex;
  }

  private createParkGrassTexture(): THREE.CanvasTexture {
    const size = 256;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d')!;

    // Mowed lawn stripe pattern
    for (let i = 0; i < 4; i++) {
      ctx.fillStyle = i % 2 === 0 ? '#499c52' : '#53a95b';
      ctx.fillRect(i * 64, 0, 64, size);
    }

    let s = 4242;
    const rand = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let i = 0; i < 1600; i++) {
      ctx.fillStyle = rand() > 0.5 ? 'rgba(255,255,255,0.06)' : 'rgba(20,60,25,0.08)';
      ctx.fillRect(rand() * size, rand() * size, 2, 3);
    }

    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    return tex;
  }

  private createHelipadTexture(): THREE.CanvasTexture {
    const size = 256;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d')!;

    ctx.fillStyle = '#334155';
    ctx.fillRect(0, 0, size, size);

    ctx.strokeStyle = '#94a3b8';
    ctx.lineWidth = 8;
    ctx.strokeRect(10, 10, size - 20, size - 20);

    // Yellow outer landing circle
    ctx.strokeStyle = '#facc15';
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.5, 92, 0, Math.PI * 2);
    ctx.stroke();

    // Bold 'H'
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(82, 66, 20, 124);
    ctx.fillRect(154, 66, 20, 124);
    ctx.fillRect(82, 118, 92, 20);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    return tex;
  }

  private createPrecinctSignTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 96;
    const ctx = canvas.getContext('2d')!;

    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, 512, 96);

    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 6;
    ctx.strokeRect(6, 6, 500, 84);

    ctx.fillStyle = '#e0f2fe';
    ctx.font = 'bold 46px "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('CITY POLICE PRECINCT', 256, 50);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    return tex;
  }

  // ---------------------------------------------------------------------------
  // Resource Tracking & Cleanup
  // ---------------------------------------------------------------------------

  private trackStaticCollider(collider: { handle: number; parent(): { handle: number } | null }): void {
    this.staticColliderHandles.push(collider.handle);
    const parent = collider.parent();
    if (parent) {
      this.staticBodyHandles.push(parent.handle);
    }
  }

  private clearWorld(): void {
    for (const handle of this.staticBodyHandles) {
      const body = this.physics.world.getRigidBody(handle);
      if (body) {
        this.physics.removeRigidBody(body);
      }
    }
    for (const handle of this.staticColliderHandles) {
      this.physics.unregisterCollider(handle);
    }
    this.staticBodyHandles.length = 0;
    this.staticColliderHandles.length = 0;

    while (this.group.children.length > 0) {
      this.group.remove(this.group.children[0]);
    }

    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
    this.buildingMatCache.clear();
    this.buildingMeshes.length = 0;
    this.trafficPoleSignals.length = 0;
    this.lastIntersectionPhase.length = 0;
    this.fountainDroplets.length = 0;
    this.beacons.length = 0;
    this.signalLensMesh = null;
    this.fountainWaterMesh = null;
    this.fountainDropletsMesh = null;
    this.built = false;
  }
}
