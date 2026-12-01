import {
  PropKind,
  Rect2D,
  SignalColor,
  TrafficLightPhase,
  Vec2,
  Vec3,
  VehicleType,
} from '../types';

export type CardinalDir = 'N' | 'S' | 'E' | 'W';
export type RoadAxis = 'NS' | 'EW';

export interface RoadSegmentDef {
  id: string;
  name: string;
  axis: RoadAxis;
  centerCoord: number;
  start: number;
  end: number;
  width: number;
  rect: Rect2D;
}

export interface TrafficLightPoleDef {
  id: string;
  intersectionId: string;
  intersectionIndex: number;
  axis: RoadAxis;
  position: Vec3;
  yaw: number;
}

export interface CrosswalkDef {
  id: string;
  intersectionId: string;
  intersectionIndex: number;
  /** Axis pedestrians travel along when using this crosswalk ('NS' crosses EW road, 'EW' crosses NS road). */
  crossAxis: RoadAxis;
  center: Vec3;
  length: number;
  width: number;
}

export interface IntersectionDef {
  id: string;
  index: number;
  row: number;
  col: number;
  x: number;
  z: number;
  phaseOffset: number;
  trafficLights: TrafficLightPoleDef[];
  crosswalks: CrosswalkDef[];
}

export type BlockDistrict = 'park' | 'downtown' | 'commercial' | 'civic' | 'residential';

export interface CityBlockDef {
  id: string;
  row: number;
  col: number;
  district: BlockDistrict;
  sidewalkRect: Rect2D;
  innerRect: Rect2D;
}

export type BuildingStyle = 'modern_glass' | 'brick_shop' | 'apartment' | 'civic_tower' | 'diner';
export type RoofFeature = 'ac' | 'antenna' | 'helipad' | 'parapet';

export interface BuildingDef {
  id: string;
  blockId: string;
  rect: Rect2D;
  center: Vec3;
  size: Vec3;
  height: number;
  style: BuildingStyle;
  roofFeature: RoofFeature;
  primaryColor: string;
  accentColor: string;
  windowColor: string;
  hasShopfront: boolean;
  isOuterRim: boolean;
}

export interface ParkDef {
  rect: Rect2D;
  fountainPos: Vec3;
  fountainRadius: number;
  trees: Vec3[];
  benches: Array<{ position: Vec3; yaw: number }>;
}

export interface StreetLampDef {
  id: string;
  position: Vec3;
  yaw: number;
}

export interface RoadNode {
  id: string;
  x: number;
  z: number;
  dir: CardinalDir;
  yaw: number;
  kind: 'entry' | 'exit';
  intersectionIndex: number;
  intersectionId: string;
  axis: RoadAxis;
  nextNodeIds: string[];
}

export interface SidewalkEdge {
  toId: string;
  isCrosswalk: boolean;
  crossAxis?: RoadAxis;
  intersectionIndex?: number;
}

export interface SidewalkNode {
  id: string;
  x: number;
  y: number;
  z: number;
  isParkNode: boolean;
  edges: SidewalkEdge[];
}

export interface VehicleSpawnDef {
  id: string;
  type: VehicleType;
  position: Vec3;
  yaw: number;
  driver: 'ai' | 'parked';
  startNodeId?: string;
}

export interface NpcSpawnDef {
  id: string;
  kind: 'civilian' | 'police';
  position: Vec3;
  yaw: number;
  nodeId: string;
}

export interface PropSpawnDef {
  id: string;
  kind: PropKind;
  position: Vec3;
  yaw: number;
}

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function dirToYaw(dir: CardinalDir): number {
  switch (dir) {
    case 'S':
      return 0;
    case 'N':
      return Math.PI;
    case 'E':
      return Math.PI / 2;
    case 'W':
      return -Math.PI / 2;
  }
}

export class CityLayout {
  readonly worldHalfSize = 100;
  readonly playableHalfSize = 95;
  readonly bounds: Rect2D = { minX: -100, maxX: 100, minZ: -100, maxZ: 100 };
  readonly roadCenters: readonly number[] = [-66, -22, 22, 66];
  readonly roadWidth = 10;
  readonly roadHalfWidth = 5;
  readonly laneOffset = 2.5;
  readonly sidewalkWidth = 3;
  readonly sidewalkHeight = 0.18;
  readonly stopLineOffset = 8.5;
  readonly trafficCycleSeconds = 20;

  readonly roads: RoadSegmentDef[] = [];
  readonly intersections: IntersectionDef[] = [];
  readonly blocks: CityBlockDef[] = [];
  readonly outerSidewalkRects: Rect2D[] = [];
  readonly buildings: BuildingDef[] = [];
  readonly park: ParkDef;
  readonly streetLamps: StreetLampDef[] = [];
  readonly roadNodes: RoadNode[] = [];
  readonly roadNodeMap = new Map<string, RoadNode>();
  readonly sidewalkNodes: SidewalkNode[] = [];
  readonly sidewalkNodeMap = new Map<string, SidewalkNode>();
  readonly playerSpawn: { position: Vec3; yaw: number };
  readonly vehicleSpawns: VehicleSpawnDef[] = [];
  readonly npcSpawns: NpcSpawnDef[] = [];
  readonly propSpawns: PropSpawnDef[] = [];

  constructor(seed = 20261201) {
    const rng = createRng(seed);

    this.buildRoads();
    this.buildIntersections();
    this.buildBlocksAndOuterSidewalks();
    this.park = this.buildPark();
    this.buildBuildings(rng);
    this.buildStreetLamps();
    this.buildRoadGraph();
    this.buildSidewalkGraph();

    // Player spawns on Central Park's west sidewalk facing North along the avenue & park
    this.playerSpawn = {
      position: { x: -15.5, y: this.sidewalkHeight + 0.05, z: 10.0 },
      yaw: Math.PI,
    };

    this.buildVehicleSpawns();
    this.buildNpcSpawns(rng);
    this.buildPropSpawns(rng);
  }

  private buildRoads(): void {
    const nsNames = ['West Harbor Ave', 'Central Ave', 'Market Ave', 'East Gate Ave'];
    const ewNames = ['North Blvd', 'Parkside St', 'Plaza St', 'South Harbor Blvd'];
    const roadSpanMin = -71;
    const roadSpanMax = 71;

    this.roadCenters.forEach((coord, idx) => {
      this.roads.push({
        id: `road_ns_${idx}`,
        name: nsNames[idx],
        axis: 'NS',
        centerCoord: coord,
        start: roadSpanMin,
        end: roadSpanMax,
        width: this.roadWidth,
        rect: {
          minX: coord - this.roadHalfWidth,
          maxX: coord + this.roadHalfWidth,
          minZ: roadSpanMin,
          maxZ: roadSpanMax,
        },
      });
      this.roads.push({
        id: `road_ew_${idx}`,
        name: ewNames[idx],
        axis: 'EW',
        centerCoord: coord,
        start: roadSpanMin,
        end: roadSpanMax,
        width: this.roadWidth,
        rect: {
          minX: roadSpanMin,
          maxX: roadSpanMax,
          minZ: coord - this.roadHalfWidth,
          maxZ: coord + this.roadHalfWidth,
        },
      });
    });
  }

  private buildIntersections(): void {
    let index = 0;
    for (let row = 0; row < this.roadCenters.length; row++) {
      for (let col = 0; col < this.roadCenters.length; col++) {
        const ix = this.roadCenters[col];
        const iz = this.roadCenters[row];
        const id = `int_${row}_${col}`;
        const phaseOffset = ((row + col) % 2) * 10;

        const poleOffset = 6.1;
        const y = this.sidewalkHeight;
        const trafficLights: TrafficLightPoleDef[] = [
          {
            id: `${id}_tl_se`,
            intersectionId: id,
            intersectionIndex: index,
            axis: 'NS',
            position: { x: ix + poleOffset, y, z: iz + poleOffset },
            yaw: 0,
          },
          {
            id: `${id}_tl_nw`,
            intersectionId: id,
            intersectionIndex: index,
            axis: 'NS',
            position: { x: ix - poleOffset, y, z: iz - poleOffset },
            yaw: Math.PI,
          },
          {
            id: `${id}_tl_sw`,
            intersectionId: id,
            intersectionIndex: index,
            axis: 'EW',
            position: { x: ix - poleOffset, y, z: iz + poleOffset },
            yaw: -Math.PI / 2,
          },
          {
            id: `${id}_tl_ne`,
            intersectionId: id,
            intersectionIndex: index,
            axis: 'EW',
            position: { x: ix + poleOffset, y, z: iz - poleOffset },
            yaw: Math.PI / 2,
          },
        ];

        const cwOffset = 6.5;
        const crosswalks: CrosswalkDef[] = [];
        if (row > 0) {
          crosswalks.push({
            id: `${id}_cw_n`,
            intersectionId: id,
            intersectionIndex: index,
            crossAxis: 'EW',
            center: { x: ix, y: 0.015, z: iz - cwOffset },
            length: 9.0,
            width: 2.4,
          });
        }
        if (row < this.roadCenters.length - 1) {
          crosswalks.push({
            id: `${id}_cw_s`,
            intersectionId: id,
            intersectionIndex: index,
            crossAxis: 'EW',
            center: { x: ix, y: 0.015, z: iz + cwOffset },
            length: 9.0,
            width: 2.4,
          });
        }
        if (col > 0) {
          crosswalks.push({
            id: `${id}_cw_w`,
            intersectionId: id,
            intersectionIndex: index,
            crossAxis: 'NS',
            center: { x: ix - cwOffset, y: 0.015, z: iz },
            length: 9.0,
            width: 2.4,
          });
        }
        if (col < this.roadCenters.length - 1) {
          crosswalks.push({
            id: `${id}_cw_e`,
            intersectionId: id,
            intersectionIndex: index,
            crossAxis: 'NS',
            center: { x: ix + cwOffset, y: 0.015, z: iz },
            length: 9.0,
            width: 2.4,
          });
        }

        this.intersections.push({
          id,
          index,
          row,
          col,
          x: ix,
          z: iz,
          phaseOffset,
          trafficLights,
          crosswalks,
        });
        index++;
      }
    }
  }

  private buildBlocksAndOuterSidewalks(): void {
    const districts: BlockDistrict[][] = [
      ['residential', 'downtown', 'civic'],
      ['commercial', 'park', 'downtown'],
      ['residential', 'commercial', 'commercial'],
    ];

    for (let row = 0; row < this.roadCenters.length - 1; row++) {
      for (let col = 0; col < this.roadCenters.length - 1; col++) {
        const minX = this.roadCenters[col] + this.roadHalfWidth;
        const maxX = this.roadCenters[col + 1] - this.roadHalfWidth;
        const minZ = this.roadCenters[row] + this.roadHalfWidth;
        const maxZ = this.roadCenters[row + 1] - this.roadHalfWidth;
        const sw = this.sidewalkWidth;

        this.blocks.push({
          id: `block_${row}_${col}`,
          row,
          col,
          district: districts[row][col],
          sidewalkRect: { minX, maxX, minZ, maxZ },
          innerRect: {
            minX: minX + sw,
            maxX: maxX - sw,
            minZ: minZ + sw,
            maxZ: maxZ - sw,
          },
        });
      }
    }

    // Continuous 4m outer promenade sidewalk around the outer loop roads (-71..71)
    this.outerSidewalkRects.push(
      { minX: -75, maxX: 75, minZ: -75, maxZ: -71 }, // North
      { minX: -75, maxX: 75, minZ: 71, maxZ: 75 },   // South
      { minX: -75, maxX: -71, minZ: -71, maxZ: 71 }, // West
      { minX: 71, maxX: 75, minZ: -71, maxZ: 71 },   // East
    );
  }

  private buildPark(): ParkDef {
    const parkBlock = this.blocks.find((b) => b.district === 'park')!;
    const r = parkBlock.innerRect; // [-14, 14] x [-14, 14]
    const y = this.sidewalkHeight;

    const trees: Vec3[] = [
      { x: -11.5, y, z: -11.5 },
      { x: 11.5, y, z: -11.5 },
      { x: -11.5, y, z: 11.5 },
      { x: 11.5, y, z: 11.5 },
      { x: -11.5, y, z: -5.5 },
      { x: 11.5, y, z: -5.5 },
      { x: -11.5, y, z: 5.5 },
      { x: 11.5, y, z: 5.5 },
      { x: -5.5, y, z: -11.5 },
      { x: 5.5, y, z: -11.5 },
      { x: -5.5, y, z: 11.5 },
      { x: 5.5, y, z: 11.5 },
    ];

    const benches: Array<{ position: Vec3; yaw: number }> = [
      { position: { x: 0, y, z: -5.6 }, yaw: 0 },
      { position: { x: 0, y, z: 5.6 }, yaw: Math.PI },
      { position: { x: -5.6, y, z: 0 }, yaw: Math.PI / 2 },
      { position: { x: 5.6, y, z: 0 }, yaw: -Math.PI / 2 },
    ];

    return {
      rect: { ...r },
      fountainPos: { x: 0, y, z: 0 },
      fountainRadius: 3.3,
      trees,
      benches,
    };
  }

  private buildBuildings(rng: () => number): void {
    const palettes: Record<
      BuildingStyle,
      Array<{ primary: string; accent: string; window: string }>
    > = {
      modern_glass: [
        { primary: '#32485c', accent: '#4ea8de', window: '#9be7ff' },
        { primary: '#2d3a4b', accent: '#64dfdf', window: '#bde0fe' },
        { primary: '#3d4f60', accent: '#90e0ef', window: '#caf0f8' },
      ],
      brick_shop: [
        { primary: '#b55239', accent: '#f4a261', window: '#ffe8a3' },
        { primary: '#9c4a3c', accent: '#e9c46a', window: '#fff1b8' },
        { primary: '#8d5b4c', accent: '#f28482', window: '#ffe5b4' },
      ],
      apartment: [
        { primary: '#d8cbb8', accent: '#52796f', window: '#ffeaa7' },
        { primary: '#c9b8a3', accent: '#e76f51', window: '#ffea99' },
        { primary: '#b8c0c8', accent: '#457b9d', window: '#fff3b0' },
      ],
      civic_tower: [
        { primary: '#37475a', accent: '#3a86ff', window: '#a8dadc' },
        { primary: '#495867', accent: '#f7b801', window: '#e0fbfc' },
      ],
      diner: [
        { primary: '#e63946', accent: '#f1faee', window: '#ffea9f' },
        { primary: '#f77f00', accent: '#fcbf49', window: '#fff3b0' },
      ],
    };

    const roofFeatures: RoofFeature[] = ['ac', 'antenna', 'helipad', 'parapet'];

    const addBuilding = (
      id: string,
      blockId: string,
      rect: Rect2D,
      height: number,
      style: BuildingStyle,
      isOuterRim: boolean,
      forcedRoof?: RoofFeature,
    ) => {
      const paletteList = palettes[style];
      const pal = paletteList[Math.floor(rng() * paletteList.length)];
      const width = rect.maxX - rect.minX;
      const depth = rect.maxZ - rect.minZ;
      const cx = (rect.minX + rect.maxX) * 0.5;
      const cz = (rect.minZ + rect.maxZ) * 0.5;
      const baseY = this.sidewalkHeight;
      const roof =
        forcedRoof ??
        (height >= 24 ? (rng() > 0.5 ? 'helipad' : 'antenna') : roofFeatures[Math.floor(rng() * 2) === 0 ? 0 : 3]);

      this.buildings.push({
        id,
        blockId,
        rect,
        center: { x: cx, y: baseY + height * 0.5, z: cz },
        size: { x: width, y: height, z: depth },
        height,
        style,
        roofFeature: roof,
        primaryColor: pal.primary,
        accentColor: pal.accent,
        windowColor: pal.window,
        hasShopfront: style === 'brick_shop' || style === 'diner',
        isOuterRim,
      });
    };

    // Subdivide the 8 non-park interior blocks (each innerRect is 28m x 28m)
    for (const block of this.blocks) {
      if (block.district === 'park') continue;
      const { minX, maxX, minZ, maxZ } = block.innerRect;
      const midX = (minX + maxX) * 0.5;
      const midZ = (minZ + maxZ) * 0.5;
      const gap = 1.2;

      if (block.district === 'civic') {
        // Large Police Precinct / Civic complex + side annex
        addBuilding(
          `${block.id}_precinct`,
          block.id,
          { minX: minX + 0.5, maxX: maxX - 0.5, minZ: minZ + 0.5, maxZ: midZ + 2.0 },
          15.5,
          'civic_tower',
          false,
          'helipad',
        );
        addBuilding(
          `${block.id}_annex`,
          block.id,
          { minX: minX + 0.5, maxX: midX - gap, minZ: midZ + 4.0, maxZ: maxZ - 0.5 },
          10.5,
          'brick_shop',
          false,
        );
        addBuilding(
          `${block.id}_tower`,
          block.id,
          { minX: midX + gap, maxX: maxX - 0.5, minZ: midZ + 4.0, maxZ: maxZ - 0.5 },
          21.0,
          'modern_glass',
          false,
        );
        continue;
      }

      if (block.district === 'downtown') {
        // 3-4 tall varied downtown buildings
        const tallLeft = 24 + rng() * 10;
        const tallRight = 20 + rng() * 12;
        addBuilding(
          `${block.id}_b0`,
          block.id,
          { minX: minX + 0.5, maxX: midX - gap, minZ: minZ + 0.5, maxZ: midZ - gap },
          tallLeft,
          'modern_glass',
          false,
        );
        addBuilding(
          `${block.id}_b1`,
          block.id,
          { minX: midX + gap, maxX: maxX - 0.5, minZ: minZ + 0.5, maxZ: maxZ - 0.5 },
          tallRight,
          'civic_tower',
          false,
        );
        addBuilding(
          `${block.id}_b2`,
          block.id,
          { minX: minX + 0.5, maxX: midX - gap, minZ: midZ + gap, maxZ: maxZ - 0.5 },
          13 + rng() * 6,
          'brick_shop',
          false,
        );
        continue;
      }

      // Commercial & Residential: 4 distinct buildings per block
      const quadrants: Rect2D[] = [
        { minX: minX + 0.5, maxX: midX - gap, minZ: minZ + 0.5, maxZ: midZ - gap },
        { minX: midX + gap, maxX: maxX - 0.5, minZ: minZ + 0.5, maxZ: midZ - gap },
        { minX: minX + 0.5, maxX: midX - gap, minZ: midZ + gap, maxZ: maxZ - 0.5 },
        { minX: midX + gap, maxX: maxX - 0.5, minZ: midZ + gap, maxZ: maxZ - 0.5 },
      ];

      quadrants.forEach((qRect, qi) => {
        const style: BuildingStyle =
          block.district === 'commercial'
            ? qi === 0
              ? 'diner'
              : qi % 2 === 0
                ? 'brick_shop'
                : 'modern_glass'
            : qi % 2 === 0
              ? 'apartment'
              : 'brick_shop';
        const h =
          style === 'diner'
            ? 6.5 + rng() * 2.5
            : block.district === 'commercial'
              ? 10 + rng() * 11
              : 9 + rng() * 8;
        addBuilding(`${block.id}_b${qi}`, block.id, qRect, h, style, false);
      });
    }

    // Outer skyline rim buildings (outside the 4m outer sidewalk at +-75, inside +-96)
    const rimRanges: Array<[number, number]> = [
      [-68, -42],
      [-36, -10],
      [10, 36],
      [42, 68],
    ];
    rimRanges.forEach(([a, b], idx) => {
      const styleA: BuildingStyle = idx % 2 === 0 ? 'apartment' : 'modern_glass';
      const styleB: BuildingStyle = idx % 2 === 0 ? 'brick_shop' : 'civic_tower';
      addBuilding(`outer_n_${idx}`, 'outer_n', { minX: a, maxX: b, minZ: -94, maxZ: -78 }, 14 + rng() * 14, styleA, true);
      addBuilding(`outer_s_${idx}`, 'outer_s', { minX: a, maxX: b, minZ: 78, maxZ: 94 }, 13 + rng() * 14, styleB, true);
      addBuilding(`outer_w_${idx}`, 'outer_w', { minX: -94, maxX: -78, minZ: a, maxZ: b }, 14 + rng() * 12, styleB, true);
      addBuilding(`outer_e_${idx}`, 'outer_e', { minX: 78, maxX: 94, minZ: a, maxZ: b }, 15 + rng() * 15, styleA, true);
    });
  }

  private buildStreetLamps(): void {
    let idx = 0;
    const y = this.sidewalkHeight;
    for (const block of this.blocks) {
      const { minX, maxX, minZ, maxZ } = block.sidewalkRect;
      const midX = (minX + maxX) * 0.5;
      const midZ = (minZ + maxZ) * 0.5;
      const inset = 1.0;

      this.streetLamps.push(
        { id: `lamp_${idx++}`, position: { x: midX, y, z: minZ + inset }, yaw: Math.PI },
        { id: `lamp_${idx++}`, position: { x: midX, y, z: maxZ - inset }, yaw: 0 },
        { id: `lamp_${idx++}`, position: { x: minX + inset, y, z: midZ }, yaw: -Math.PI / 2 },
        { id: `lamp_${idx++}`, position: { x: maxX - inset, y, z: midZ }, yaw: Math.PI / 2 },
      );
    }
  }

  private buildRoadGraph(): void {
    const n = this.roadCenters.length;
    const off = this.laneOffset; // 2.5m
    const stop = this.stopLineOffset; // 8.5m

    const getOrCreateNode = (
      id: string,
      x: number,
      z: number,
      dir: CardinalDir,
      kind: 'entry' | 'exit',
      intersectionIndex: number,
      intersectionId: string,
      axis: RoadAxis,
    ): RoadNode => {
      const existing = this.roadNodeMap.get(id);
      if (existing) return existing;
      const node: RoadNode = {
        id,
        x,
        z,
        dir,
        yaw: dirToYaw(dir),
        kind,
        intersectionIndex,
        intersectionId,
        axis,
        nextNodeIds: [],
      };
      this.roadNodes.push(node);
      this.roadNodeMap.set(id, node);
      return node;
    };

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const inter = this.intersections[r * n + c];
        const ix = inter.x;
        const iz = inter.z;

        const entries: Partial<Record<CardinalDir, RoadNode>> = {};
        const exits: Partial<Record<CardinalDir, RoadNode>> = {};

        // North arm exists when r > 0 (road extends toward -Z)
        if (r > 0) {
          entries.S = getOrCreateNode(
            `rn_${r}_${c}_in_S`,
            ix - off,
            iz - stop,
            'S',
            'entry',
            inter.index,
            inter.id,
            'NS',
          );
          exits.N = getOrCreateNode(
            `rn_${r}_${c}_out_N`,
            ix + off,
            iz - stop,
            'N',
            'exit',
            inter.index,
            inter.id,
            'NS',
          );
        }
        // South arm exists when r < n - 1 (road extends toward +Z)
        if (r < n - 1) {
          entries.N = getOrCreateNode(
            `rn_${r}_${c}_in_N`,
            ix + off,
            iz + stop,
            'N',
            'entry',
            inter.index,
            inter.id,
            'NS',
          );
          exits.S = getOrCreateNode(
            `rn_${r}_${c}_out_S`,
            ix - off,
            iz + stop,
            'S',
            'exit',
            inter.index,
            inter.id,
            'NS',
          );
        }
        // West arm exists when c > 0 (road extends toward -X)
        if (c > 0) {
          entries.E = getOrCreateNode(
            `rn_${r}_${c}_in_E`,
            ix - stop,
            iz + off,
            'E',
            'entry',
            inter.index,
            inter.id,
            'EW',
          );
          exits.W = getOrCreateNode(
            `rn_${r}_${c}_out_W`,
            ix - stop,
            iz - off,
            'W',
            'exit',
            inter.index,
            inter.id,
            'EW',
          );
        }
        // East arm exists when c < n - 1 (road extends toward +X)
        if (c < n - 1) {
          entries.W = getOrCreateNode(
            `rn_${r}_${c}_in_W`,
            ix + stop,
            iz - off,
            'W',
            'entry',
            inter.index,
            inter.id,
            'EW',
          );
          exits.E = getOrCreateNode(
            `rn_${r}_${c}_out_E`,
            ix + stop,
            iz + off,
            'E',
            'exit',
            inter.index,
            inter.id,
            'EW',
          );
        }

        // Connect each incoming entry inside this intersection to valid non-U-turn exits
        const opposite: Record<CardinalDir, CardinalDir> = { N: 'S', S: 'N', E: 'W', W: 'E' };
        (Object.keys(entries) as CardinalDir[]).forEach((inDir) => {
          const entryNode = entries[inDir]!;
          (Object.keys(exits) as CardinalDir[]).forEach((outDir) => {
            if (outDir !== opposite[inDir]) {
              entryNode.nextNodeIds.push(exits[outDir]!.id);
            }
          });
          // Fallback if ever needed (cannot occur in closed 4x4 grid)
          if (entryNode.nextNodeIds.length === 0 && exits[opposite[inDir]]) {
            entryNode.nextNodeIds.push(exits[opposite[inDir]]!.id);
          }
        });
      }
    }

    // Connect road segments between adjacent intersections
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        if (c < n - 1) {
          // Eastbound: (r, c) out_E -> (r, c+1) in_E
          const outE = this.roadNodeMap.get(`rn_${r}_${c}_out_E`);
          const inE = this.roadNodeMap.get(`rn_${r}_${c + 1}_in_E`);
          if (outE && inE) outE.nextNodeIds.push(inE.id);

          // Westbound: (r, c+1) out_W -> (r, c) in_W
          const outW = this.roadNodeMap.get(`rn_${r}_${c + 1}_out_W`);
          const inW = this.roadNodeMap.get(`rn_${r}_${c}_in_W`);
          if (outW && inW) outW.nextNodeIds.push(inW.id);
        }
        if (r < n - 1) {
          // Southbound: (r, c) out_S -> (r+1, c) in_S
          const outS = this.roadNodeMap.get(`rn_${r}_${c}_out_S`);
          const inS = this.roadNodeMap.get(`rn_${r + 1}_${c}_in_S`);
          if (outS && inS) outS.nextNodeIds.push(inS.id);

          // Northbound: (r+1, c) out_N -> (r, c) in_N
          const outN = this.roadNodeMap.get(`rn_${r + 1}_${c}_out_N`);
          const inN = this.roadNodeMap.get(`rn_${r}_${c}_in_N`);
          if (outN && inN) outN.nextNodeIds.push(inN.id);
        }
      }
    }
  }

  private buildSidewalkGraph(): void {
    const y = this.sidewalkHeight;
    const addNode = (id: string, x: number, z: number, isParkNode = false): SidewalkNode => {
      const existing = this.sidewalkNodeMap.get(id);
      if (existing) return existing;
      const node: SidewalkNode = { id, x, y, z, isParkNode, edges: [] };
      this.sidewalkNodes.push(node);
      this.sidewalkNodeMap.set(id, node);
      return node;
    };

    const connectUndirected = (
      a: SidewalkNode,
      b: SidewalkNode,
      isCrosswalk = false,
      crossAxis?: RoadAxis,
      intersectionIndex?: number,
    ) => {
      if (!a.edges.some((e) => e.toId === b.id)) {
        a.edges.push({ toId: b.id, isCrosswalk, crossAxis, intersectionIndex });
      }
      if (!b.edges.some((e) => e.toId === a.id)) {
        b.edges.push({ toId: a.id, isCrosswalk, crossAxis, intersectionIndex });
      }
    };

    // Each interior block has 4 sidewalk corner nodes inset 1.5m from curb
    for (const block of this.blocks) {
      const { minX, maxX, minZ, maxZ } = block.sidewalkRect;
      const inset = 1.5;
      const nw = addNode(`sw_b_${block.row}_${block.col}_nw`, minX + inset, minZ + inset);
      const ne = addNode(`sw_b_${block.row}_${block.col}_ne`, maxX - inset, minZ + inset);
      const sw = addNode(`sw_b_${block.row}_${block.col}_sw`, minX + inset, maxZ - inset);
      const se = addNode(`sw_b_${block.row}_${block.col}_se`, maxX - inset, maxZ - inset);

      connectUndirected(nw, ne);
      connectUndirected(ne, se);
      connectUndirected(se, sw);
      connectUndirected(sw, nw);
    }

    // Connect adjacent block corners across crosswalks
    const blockCorners = (r: number, c: number) => ({
      nw: this.sidewalkNodeMap.get(`sw_b_${r}_${c}_nw`)!,
      ne: this.sidewalkNodeMap.get(`sw_b_${r}_${c}_ne`)!,
      sw: this.sidewalkNodeMap.get(`sw_b_${r}_${c}_sw`)!,
      se: this.sidewalkNodeMap.get(`sw_b_${r}_${c}_se`)!,
    });

    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const cur = blockCorners(r, c);
        if (c < 2) {
          const east = blockCorners(r, c + 1);
          const interN = this.intersections[r * 4 + (c + 1)];
          const interS = this.intersections[(r + 1) * 4 + (c + 1)];
          connectUndirected(cur.ne, east.nw, true, 'EW', interN.index);
          connectUndirected(cur.se, east.sw, true, 'EW', interS.index);
        }
        if (r < 2) {
          const south = blockCorners(r + 1, c);
          const interW = this.intersections[(r + 1) * 4 + c];
          const interE = this.intersections[(r + 1) * 4 + (c + 1)];
          connectUndirected(cur.sw, south.nw, true, 'NS', interW.index);
          connectUndirected(cur.se, south.ne, true, 'NS', interE.index);
        }
      }
    }

    // Add Central Park interior loop nodes connected to Park sidewalk midpoints
    const parkBlock = this.blocks.find((b) => b.district === 'park')!;
    const pCorners = blockCorners(parkBlock.row, parkBlock.col);
    const pMidN = addNode('sw_park_mid_n', 0, -15.5, true);
    const pMidS = addNode('sw_park_mid_s', 0, 15.5, true);
    const pMidW = addNode('sw_park_mid_w', -15.5, 0, true);
    const pMidE = addNode('sw_park_mid_e', 15.5, 0, true);

    connectUndirected(pCorners.nw, pMidN);
    connectUndirected(pMidN, pCorners.ne);
    connectUndirected(pCorners.ne, pMidE);
    connectUndirected(pMidE, pCorners.se);
    connectUndirected(pCorners.se, pMidS);
    connectUndirected(pMidS, pCorners.sw);
    connectUndirected(pCorners.sw, pMidW);
    connectUndirected(pMidW, pCorners.nw);

    const pRingN = addNode('sw_park_ring_n', 0, -8.5, true);
    const pRingS = addNode('sw_park_ring_s', 0, 8.5, true);
    const pRingW = addNode('sw_park_ring_w', -8.5, 0, true);
    const pRingE = addNode('sw_park_ring_e', 8.5, 0, true);

    connectUndirected(pMidN, pRingN);
    connectUndirected(pMidS, pRingS);
    connectUndirected(pMidW, pRingW);
    connectUndirected(pMidE, pRingE);
    connectUndirected(pRingN, pRingE);
    connectUndirected(pRingE, pRingS);
    connectUndirected(pRingS, pRingW);
    connectUndirected(pRingW, pRingN);
  }

  private buildVehicleSpawns(): void {
    // 1. Parked starter cars right near the player spawn & key landmarks
    this.vehicleSpawns.push(
      {
        id: 'veh_starter_sports',
        type: 'sports',
        position: { x: -19.5, y: 0.65, z: 12.0 },
        yaw: Math.PI,
        driver: 'parked',
      },
      {
        id: 'veh_park_sedan',
        type: 'sedan',
        position: { x: 19.5, y: 0.65, z: -8.0 },
        yaw: 0,
        driver: 'parked',
      },
      {
        id: 'veh_plaza_taxi',
        type: 'taxi',
        position: { x: 8.0, y: 0.65, z: 19.5 },
        yaw: Math.PI / 2,
        driver: 'parked',
      },
      {
        id: 'veh_precinct_police',
        type: 'police',
        position: { x: 24.5, y: 0.65, z: -38.0 },
        yaw: Math.PI,
        driver: 'parked',
      },
    );

    // 2. Active AI traffic vehicles distributed around the road graph
    const trafficPlans: Array<{ id: string; type: VehicleType; nodeId: string }> = [
      { id: 'veh_ai_01', type: 'sedan', nodeId: 'rn_0_1_out_E' },
      { id: 'veh_ai_02', type: 'taxi', nodeId: 'rn_1_2_out_S' },
      { id: 'veh_ai_03', type: 'sports', nodeId: 'rn_2_2_out_W' },
      { id: 'veh_ai_04', type: 'sedan', nodeId: 'rn_2_0_out_N' },
      { id: 'veh_ai_05', type: 'police', nodeId: 'rn_0_3_out_S' },
      { id: 'veh_ai_06', type: 'taxi', nodeId: 'rn_3_1_out_W' },
      { id: 'veh_ai_07', type: 'sedan', nodeId: 'rn_1_0_out_E' },
      { id: 'veh_ai_08', type: 'sports', nodeId: 'rn_3_2_out_N' },
      { id: 'veh_ai_09', type: 'taxi', nodeId: 'rn_0_2_out_W' },
      { id: 'veh_ai_10', type: 'sedan', nodeId: 'rn_2_3_out_N' },
    ];

    trafficPlans.forEach((plan) => {
      const node = this.roadNodeMap.get(plan.nodeId);
      if (!node) return;
      this.vehicleSpawns.push({
        id: plan.id,
        type: plan.type,
        position: { x: node.x, y: 0.65, z: node.z },
        yaw: node.yaw,
        driver: 'ai',
        startNodeId: node.id,
      });
    });
  }

  private buildNpcSpawns(rng: () => number): void {
    const walkNodes = this.sidewalkNodes.filter((n) => !n.id.includes('ring'));
    for (let i = 0; i < 24; i++) {
      const node = walkNodes[(i * 3 + Math.floor(rng() * 3)) % walkNodes.length];
      this.npcSpawns.push({
        id: `npc_civ_${i}`,
        kind: 'civilian',
        position: {
          x: node.x + (rng() - 0.5) * 0.8,
          y: node.y + 0.05,
          z: node.z + (rng() - 0.5) * 0.8,
        },
        yaw: rng() * Math.PI * 2,
        nodeId: node.id,
      });
    }

    // 3 patrolling foot officers
    const copNodes = ['sw_b_0_2_se', 'sw_b_1_1_ne', 'sw_b_2_1_nw'];
    copNodes.forEach((nodeId, idx) => {
      const node = this.sidewalkNodeMap.get(nodeId) ?? this.sidewalkNodes[0];
      this.npcSpawns.push({
        id: `npc_cop_patrol_${idx}`,
        kind: 'police',
        position: { x: node.x, y: node.y + 0.05, z: node.z },
        yaw: 0,
        nodeId: node.id,
      });
    });
  }

  private buildPropSpawns(rng: () => number): void {
    let idx = 0;
    const y = this.sidewalkHeight;

    // Fire hydrants & trash bins near block corners
    for (const block of this.blocks) {
      const { minX, maxX, minZ, maxZ } = block.sidewalkRect;
      this.propSpawns.push(
        { id: `prop_${idx++}`, kind: 'hydrant', position: { x: minX + 0.85, y, z: minZ + 4.2 }, yaw: 0 },
        { id: `prop_${idx++}`, kind: 'trash_bin', position: { x: maxX - 0.9, y, z: maxZ - 4.2 }, yaw: Math.PI },
      );

      if (block.district !== 'park') {
        this.propSpawns.push({
          id: `prop_${idx++}`,
          kind: 'crate',
          position: { x: maxX - 2.3, y, z: minZ + 1.8 },
          yaw: rng() * Math.PI,
        });
      }
    }

    // Traffic cones & construction barriers near a downtown corner & precinct
    const coneCoords: Vec2[] = [
      { x: 16.3, z: -28.0 },
      { x: 16.3, z: -30.5 },
      { x: 16.3, z: -33.0 },
      { x: -27.7, z: 15.0 },
      { x: -27.7, z: 12.5 },
      { x: 27.7, z: 28.5 },
      { x: 30.2, z: 28.5 },
    ];
    coneCoords.forEach((c) => {
      this.propSpawns.push({
        id: `prop_${idx++}`,
        kind: 'cone',
        position: { x: c.x, y, z: c.z },
        yaw: 0,
      });
    });

    const barrierCoords: Array<{ x: number; z: number; yaw: number }> = [
      { x: 27.8, z: -35.0, yaw: Math.PI / 2 },
      { x: 27.8, z: -41.0, yaw: Math.PI / 2 },
      { x: -15.5, z: -28.2, yaw: 0 },
      { x: -11.5, z: -28.2, yaw: 0 },
    ];
    barrierCoords.forEach((b) => {
      this.propSpawns.push({
        id: `prop_${idx++}`,
        kind: 'barrier',
        position: { x: b.x, y, z: b.z },
        yaw: b.yaw,
      });
    });
  }

  /**
   * Returns the active traffic light phase at `timeSec` for a given intersection index.
   */
  getTrafficLightPhase(timeSec: number, intersectionIndex = 0): TrafficLightPhase {
    const inter = this.intersections[intersectionIndex];
    const offset = inter ? inter.phaseOffset : 0;
    const t = (((timeSec + offset) % this.trafficCycleSeconds) + this.trafficCycleSeconds) % this.trafficCycleSeconds;
    if (t < 8) return 'NS_GREEN';
    if (t < 10) return 'NS_YELLOW';
    if (t < 18) return 'EW_GREEN';
    return 'EW_YELLOW';
  }

  /**
   * Returns the signal color ('green' | 'yellow' | 'red') seen by traffic moving along `axis`.
   */
  getSignalForAxis(timeSec: number, axis: RoadAxis, intersectionIndex = 0): SignalColor {
    const phase = this.getTrafficLightPhase(timeSec, intersectionIndex);
    if (axis === 'NS') {
      if (phase === 'NS_GREEN') return 'green';
      if (phase === 'NS_YELLOW') return 'yellow';
      return 'red';
    }
    if (phase === 'EW_GREEN') return 'green';
    if (phase === 'EW_YELLOW') return 'yellow';
    return 'red';
  }

  /**
   * True when vehicles approaching `intersectionIndex` along `axis` should brake before the stop line.
   */
  shouldStopAtIntersection(timeSec: number, axis: RoadAxis, intersectionIndex = 0): boolean {
    return this.getSignalForAxis(timeSec, axis, intersectionIndex) !== 'green';
  }

  /**
   * True when pedestrians on a crosswalk with travel axis `crossAxis` have a walk signal.
   */
  canPedestrianCross(timeSec: number, crossAxis: RoadAxis, intersectionIndex = 0): boolean {
    const phase = this.getTrafficLightPhase(timeSec, intersectionIndex);
    return crossAxis === 'NS' ? phase === 'NS_GREEN' : phase === 'EW_GREEN';
  }

  nearestRoadNode(x: number, z: number, kind?: 'entry' | 'exit'): RoadNode {
    let best = this.roadNodes[0];
    let bestDistSq = Infinity;
    for (const node of this.roadNodes) {
      if (kind && node.kind !== kind) continue;
      const dx = node.x - x;
      const dz = node.z - z;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        best = node;
      }
    }
    return best;
  }

  nearestSidewalkNode(x: number, z: number): SidewalkNode {
    let best = this.sidewalkNodes[0];
    let bestDistSq = Infinity;
    for (const node of this.sidewalkNodes) {
      const dx = node.x - x;
      const dz = node.z - z;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        best = node;
      }
    }
    return best;
  }

  /**
   * Finds a road node at `[minDist, maxDist]` from `(x, z)` for spawning pursuing police cars.
   */
  getPoliceSpawnNear(
    x: number,
    z: number,
    minDist = 38,
    maxDist = 85,
  ): { position: Vec3; yaw: number; nodeId: string } {
    const candidates = this.roadNodes.filter((n) => {
      const d = Math.hypot(n.x - x, n.z - z);
      return d >= minDist && d <= maxDist;
    });
    const list = candidates.length > 0 ? candidates : this.roadNodes;
    // Prefer the candidate closest to the ideal ~55m ring
    let best = list[0];
    let bestScore = Infinity;
    for (const node of list) {
      const d = Math.hypot(node.x - x, node.z - z);
      const score = Math.abs(d - 55);
      if (score < bestScore) {
        bestScore = score;
        best = node;
      }
    }
    return {
      position: { x: best.x, y: 0.65, z: best.z },
      yaw: best.yaw,
      nodeId: best.id,
    };
  }

  getParkArea(): ParkDef {
    return this.park;
  }

  getCityBounds(): Rect2D {
    return this.bounds;
  }

  getBlockAt(x: number, z: number): CityBlockDef | undefined {
    return this.blocks.find(
      (b) =>
        x >= b.sidewalkRect.minX &&
        x <= b.sidewalkRect.maxX &&
        z >= b.sidewalkRect.minZ &&
        z <= b.sidewalkRect.maxZ,
    );
  }
}
