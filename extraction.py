"""
extraction.py
GEE data pipeline for UTAE deforestation detection — Peruvian Amazon.

Exports bi-weekly Sentinel-1 composites + RADD/Hansen labels as GeoTIFFs
to Google Drive, one tile (500x500 px @ 20 m) per export task.

Output band layout per tile:
    bands 0..N*3-1  :  S1 time series [VV_t, VH_t, ratio_t] per 15-day window
    band  N*3       :  Label_RADD     (confirmed RADD alerts 2022-2024, 0/1)
    band  N*3+1     :  Label_Hansen   (Hansen GFC 2022-2024 loss, cross-val only)
    band  N*3+2     :  Mascara_Bosque (primary forest 2022 baseline, 0/1)

Study regions (geographically disjoint train / val / test split):
    TRAIN        1. Padre Abad       (Ucayali)       roads, coca, cacao
    TRAIN        2. Coronel Portillo (Ucayali)       palm oil, cattle
    TRAIN        3. Leoncio Prado    (Huanuco)       coca, coffee, cattle
    TRAIN        4. Tambopata        (Madre de Dios) illegal gold mining
    VAL          5. Alto Amazonas    (Loreto)        floodplain palm, subsistence
    TEST         6. Bagua            (Amazonas)      coffee, cacao, smallholders
"""

import ee
import sys
import datetime
from functools import reduce


PROJECT_ID = 'deforestationproject-498122'

try:
    ee.Initialize(project=PROJECT_ID)
except Exception:
    print("Authenticating with Google Earth Engine...")
    ee.Authenticate(auth_mode='localhost')
    ee.Initialize(project=PROJECT_ID)

print("GEE initialised.")

TAMANO_LOTE_M = 10000   # tile side in metres (10 km x 10 km)
ESCALA_M      = 20      # export resolution in m (native S1 GRD resolution)

# Set MODO_PRUEBA = False for the full export (can take hours and fill Drive).
MODO_PRUEBA = True
NUM_PRUEBA  = 3

FECHA_INICIO = '2022-06-01'
FECHA_FIN    = '2024-09-30'


def generar_ventanas(inicio_str, fin_str, dias=15):
    ventanas = []
    fmt   = '%Y-%m-%d'
    fecha = datetime.datetime.strptime(inicio_str, fmt).date()
    fin   = datetime.datetime.strptime(fin_str, fmt).date()
    while fecha < fin:
        siguiente = min(fecha + datetime.timedelta(days=dias), fin)
        ventanas.append((str(fecha), str(siguiente)))
        fecha = siguiente
    return ventanas


VENTANAS       = generar_ventanas(FECHA_INICIO, FECHA_FIN)
N_VENTANAS     = len(VENTANAS)
N_BANDAS_S1    = N_VENTANAS * 3
N_BANDAS_TOTAL = N_BANDAS_S1 + 3   # S1 + RADD + Hansen + forest mask


REGIONES = [

    # Padre Abad (Ucayali) — roads, coca, cacao  [TRAIN]
    {
        'nombre': 'PadreAbad',
        'adm1': 'Ucayali',
        'adm2': 'Padre Abad',
        'crs': 'EPSG:32718',        # UTM 18S
        'modo': 'provincia_completa',
        'hotspots': [],
        'carpeta': 'UTAE_PadreAbad',
        'tiles_est': 92,
        'rol': 'train',
    },

    # Coronel Portillo (Ucayali) — palm oil, cattle  [TRAIN]
    # Sampled via hotspots: industrial deforestation patterns absent in other train regions
    {
        'nombre': 'CoronelPortillo',
        'adm1': 'Ucayali',
        'adm2': 'Coronel Portillo',
        'crs': 'EPSG:32718',
        'modo': 'hotspots',
        'hotspots': [
            ee.Geometry.Point([-73.81, -8.39]).buffer(40000),   # Campo Verde (palm oil)
            ee.Geometry.Point([-75.00, -9.10]).buffer(30000),   # Von Humboldt (cattle)
        ],
        'carpeta': 'UTAE_CoronelPortillo',
        'tiles_est': 50,
        'rol': 'train',
    },

    # Leoncio Prado (Huanuco) — coca, coffee, cattle  [TRAIN]
    # GAUL 2015 uses 'Huanuco' without accent
    {
        'nombre': 'LeoncioPrado',
        'adm1': 'Huanuco',
        'adm2': 'Leoncio Prado',
        'crs': 'EPSG:32718',
        'modo': 'provincia_completa',
        'hotspots': [],
        'carpeta': 'UTAE_LeoncioPrado',
        'tiles_est': 50,
        'rol': 'train',
    },

    # Tambopata — La Pampa hotspot (Madre de Dios) — illegal gold mining  [TRAIN]
    # Mining creates ponds and bare soil with a distinct SAR signature
    {
        'nombre': 'Tambopata_LaPampa',
        'adm1': 'Madre de Dios',
        'adm2': 'Tambopata',
        'crs': 'EPSG:32719',        # UTM 19S (~70W)
        'modo': 'hotspots',
        'hotspots': [
            ee.Geometry.Point([-70.00, -12.90]).buffer(35000),  # La Pampa
        ],
        'carpeta': 'UTAE_Tambopata',
        'tiles_est': 30,
        'rol': 'train',
    },

    # Alto Amazonas — Yurimaguas hotspot (Loreto)  [VAL]
    # Different ecology (floodplain forest / varzea) from all train regions
    {
        'nombre': 'AltoAmazonas_Yurimaguas',
        'adm1': 'Loreto',
        'adm2': 'Alto Amazonas',
        'crs': 'EPSG:32718',
        'modo': 'hotspots',
        'hotspots': [
            ee.Geometry.Point([-76.10, -5.90]).buffer(45000),   # Yurimaguas + palm corridor
        ],
        'carpeta': 'UTAE_AltoAmazonas',
        'tiles_est': 38,
        'rol': 'val',
    },

    # Bagua (Amazonas) — coffee, cacao, smallholders  [TEST — use only once]
    # Montane-Amazonian transition; 1-5 ha plots; hardest generalisation case
    {
        'nombre': 'Bagua',
        'adm1': 'Amazonas',
        'adm2': 'Bagua',
        'crs': 'EPSG:32718',
        'modo': 'provincia_completa',
        'hotspots': [],
        'carpeta': 'UTAE_Bagua',
        'tiles_est': 55,
        'rol': 'test',
    },
]


def verificar_nombres_gaul(regiones):
    # Wrong name -> empty geometry; GEE silently exports a blank tile with no error.
    # GAUL 2015 uses ASCII: 'Huanuco' not 'Huánuco'.
    print("\nChecking FAO GAUL 2015 level2 names...")
    gaul     = ee.FeatureCollection("FAO/GAUL/2015/level2")
    todos_ok = True

    for r in regiones:
        fc    = (gaul.filter(ee.Filter.eq('ADM1_NAME', r['adm1']))
                     .filter(ee.Filter.eq('ADM2_NAME', r['adm2'])))
        count = fc.size().getInfo()
        ok    = count > 0
        marca = '[OK]' if ok else '[NOT FOUND]'
        print(f"  {marca:12s} {r['adm1']:20s} / {r['adm2']:25s}  ({count} feature)")
        if not ok:
            todos_ok = False

    if not todos_ok:
        print("""
ACTION REQUIRED: one or more names not found in GAUL 2015.
To look up province names:
    ee.FeatureCollection('FAO/GAUL/2015/level2') \\
      .filter(ee.Filter.eq('ADM1_NAME', 'Loreto')) \\
      .aggregate_array('ADM2_NAME').getInfo()
""")
        sys.exit(1)

    print("All GAUL names verified.\n")


def generar_grilla(region):
    # 'provincia_completa': full province extent
    # 'hotspots': tiles intersecting the union of the listed buffers
    gaul      = ee.FeatureCollection("FAO/GAUL/2015/level2")
    provincia = (gaul.filter(ee.Filter.eq('ADM1_NAME', region['adm1']))
                     .filter(ee.Filter.eq('ADM2_NAME', region['adm2'])))
    geom_prov  = provincia.geometry()
    proyeccion = ee.Projection(region['crs'])
    grilla     = geom_prov.coveringGrid(proyeccion, TAMANO_LOTE_M)

    if region['modo'] == 'hotspots':
        union_hotspots = reduce(
            lambda a, b: a.union(b, ee.ErrorMargin(1)),
            region['hotspots']
        )
        area_interes = union_hotspots.intersection(geom_prov, ee.ErrorMargin(1))
        grilla       = grilla.filterBounds(area_interes)

    if MODO_PRUEBA:
        grilla = grilla.limit(NUM_PRUEBA)

    return grilla


def get_s1_bisemanal(inicio, fin, idx, geometria):
    """
    15-day mean composite for one S1 window. Returns 3 bands: VV, VH, ratio.

    If no images are available for the window, returns fallback values (-20, -27, 7 dB)
    representing calm water — physically valid and distinct from forest, so the LTAE
    attention head learns to down-weight missing timesteps.

    The merge-with-masked-dummy pattern guarantees .mean() always has a typed image
    even when the main collection is empty, avoiding GEE type errors.
    """
    nombres = [f'S1_VV_{idx:03d}', f'S1_VH_{idx:03d}', f'S1_ratio_{idx:03d}']

    fallback = (ee.Image.constant([-20.0, -27.0, 7.0])
                  .toFloat()
                  .rename(nombres))

    def procesar(img):
        # 3x3 focal mean reduces speckle (coherent radar noise)
        vv    = img.select('VV').focalMean(radius=1, kernelType='square', units='pixels')
        vh    = img.select('VH').focalMean(radius=1, kernelType='square', units='pixels')
        ratio = vv.subtract(vh)   # VV - VH in dB == VV/VH in linear
        return (vv.rename(nombres[0])
                  .addBands(vh.rename(nombres[1]))
                  .addBands(ratio.rename(nombres[2]))
                  .toFloat())

    col = (ee.ImageCollection('COPERNICUS/S1_GRD')
             .filterBounds(geometria)
             .filterDate(inicio, fin)
             .filter(ee.Filter.eq('instrumentMode', 'IW'))
             .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
             .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
             .map(procesar))

    # dummy: fully masked image with correct dtype so .mean() never sees an empty collection
    dummy      = fallback.clip(geometria).updateMask(0)
    col_segura = col.merge(ee.ImageCollection([dummy]))

    return col_segura.mean().unmask(fallback).clip(geometria)


def construir_labels(geometria):
    """
    Build two ground-truth bands:
        Label_RADD   — primary training label; RADD Alerts >= 2 (confirmed) 2022-2024
        Label_Hansen — cross-validation only; Hansen GFC annual loss 2022-2024

    RADD is the training label because it is S1-based (same sensor as features),
    has sub-monthly latency, and operates in the wet season. Hansen (Landsat-optical)
    is kept as a second band to measure post-hoc agreement.
    """
    radd = (ee.ImageCollection('projects/radar-wur/raddalert/v1')
              .filterBounds(geometria)
              .filterDate('2022-01-01', '2024-12-31')
              .select('alert')
              .map(lambda img: img.gte(2).toFloat())   # alert >= 2: exclude low-confidence (1)
              .max()
              .rename('Label_RADD')
              .unmask(0.0)
              .clip(geometria))

    hansen_img = ee.Image("UMD/hansen/global_forest_change_2025_v1_13")
    lossyear   = hansen_img.select('lossyear')
    # lossyear encoding: 0 = no loss, 22 = 2022, 23 = 2023, 24 = 2024
    hansen = (lossyear.gte(22)
                      .And(lossyear.lte(24))
                      .toFloat()
                      .rename('Label_Hansen')
                      .unmask(0.0)
                      .clip(geometria))

    return radd.addBands(hansen)


def get_mascara_bosque(geometria):
    """
    Pixels with >= 30% tree cover in 2000 and no recorded loss before 2022.
    Used to filter training patches and restrict the loss function to forest-only pixels.

    lossyear == 0: never lost (intact through 2024)
    lossyear >= 22: lost in 2022+ so forest existed at the start of the study period
    """
    hansen_img  = ee.Image("UMD/hansen/global_forest_change_2025_v1_13")
    bosque_2000 = hansen_img.select('treecover2000').gte(30)
    lossyear    = hansen_img.select('lossyear')

    sin_perdida_prev = lossyear.eq(0).Or(lossyear.gte(22))

    return (bosque_2000.And(sin_perdida_prev)
                       .toFloat()
                       .rename('Mascara_Bosque')
                       .unmask(0.0)
                       .clip(geometria))


def exportar_region(region):
    nombre  = region['nombre']
    crs     = region['crs']
    carpeta = region['carpeta']

    print(f"\n{nombre}  ({region['modo']}, {crs})")

    grilla = generar_grilla(region)
    total  = grilla.size().getInfo()
    lotes  = grilla.toList(total)

    print(f"  {'test' if MODO_PRUEBA else 'prod'}: {total} tiles -> {carpeta}/")

    enviadas = 0
    fallidas = 0

    for i in range(total):
        try:
            geometria_lote = ee.Feature(lotes.get(i)).geometry()

            bloques_s1 = [
                get_s1_bisemanal(ini, fin, idx, geometria_lote)
                for idx, (ini, fin) in enumerate(VENTANAS)
            ]
            tensor_s1 = ee.Image.cat(bloques_s1)

            labels         = construir_labels(geometria_lote)
            mascara_bosque = get_mascara_bosque(geometria_lote)

            # Band order: [VV_0, VH_0, ratio_0, ..., VV_N, VH_N, ratio_N,
            #              Label_RADD, Label_Hansen, Mascara_Bosque]
            tensor_final = (tensor_s1
                              .addBands(labels)
                              .addBands(mascara_bosque)
                              .toFloat())

            nombre_archivo = f'UTAE_{nombre}_Lote_{i+1:03d}_de_{total:03d}'

            tarea = ee.batch.Export.image.toDrive(
                image       = tensor_final,
                description = nombre_archivo,
                folder      = carpeta,
                region      = geometria_lote,
                scale       = ESCALA_M,
                crs         = crs,
                fileFormat  = 'GeoTIFF',
                maxPixels   = 1e10,
            )
            tarea.start()
            enviadas += 1
            print(f"  [{i+1:03d}/{total}] submitted: {nombre_archivo}")

        except Exception as e:
            fallidas += 1
            print(f"  [{i+1:03d}/{total}] ERROR on tile {i+1}: {e}")

    print(f"  {nombre}: {enviadas} submitted, {fallidas} failed.")
    return enviadas, fallidas


if __name__ == '__main__':

    verificar_nombres_gaul(REGIONES)

    modo_global = f"TEST -- {NUM_PRUEBA} tiles per region" if MODO_PRUEBA \
                  else "PRODUCTION -- full tiles"
    tiles_total = NUM_PRUEBA * len(REGIONES) if MODO_PRUEBA \
                  else sum(r['tiles_est'] for r in REGIONES)

    almac_gb = tiles_total * (TAMANO_LOTE_M // ESCALA_M)**2 * N_BANDAS_TOTAL * 4 / 1e9
    print(f"{modo_global}  |  {FECHA_INICIO} -> {FECHA_FIN}")
    print(f"T={N_VENTANAS} windows, {N_BANDAS_TOTAL} bands, ~{tiles_total} tiles, ~{almac_gb:.1f} GB on Drive\n")

    total_enviadas = 0
    total_fallidas = 0

    for region in REGIONES:
        env, fall = exportar_region(region)
        total_enviadas += env
        total_fallidas += fall

    print(f"\n{total_enviadas} submitted, {total_fallidas} failed.")
    print("Monitor: https://code.earthengine.google.com/tasks")
    if MODO_PRUEBA:
        print("Set MODO_PRUEBA = False for the full export.")
