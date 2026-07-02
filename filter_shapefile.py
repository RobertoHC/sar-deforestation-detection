import geopandas as gpd
import os

SHAPEFILE_ENTRADA = "data/geobosques/Perdida_2001_2024.shp"
SHAPEFILE_SALIDA  = "data/geobosques/geobosques_peru_2024.shp"
COLUMNA_ANIO      = 'Año'
ANIO_FILTRO       = 2024

if __name__ == '__main__':
    if not os.path.exists(SHAPEFILE_ENTRADA):
        print(f"Error: file not found: {SHAPEFILE_ENTRADA}")
        print("Download from https://geobosques.minam.gob.pe and place in data/geobosques/")
        raise SystemExit(1)

    print(f"Reading {SHAPEFILE_ENTRADA} ...")
    df = gpd.read_file(SHAPEFILE_ENTRADA, engine="pyogrio")
    print(f"  {len(df):,} features loaded.")

    df_filtrado = df[df[COLUMNA_ANIO].astype(int) == ANIO_FILTRO]
    print(f"  {len(df_filtrado):,} features for {ANIO_FILTRO}.")

    if len(df_filtrado) == 0:
        print(f"Warning: filter returned 0 rows. Check column '{COLUMNA_ANIO}'.")
        raise SystemExit(1)

    print(f"Writing {SHAPEFILE_SALIDA} ...")
    df_filtrado.to_file(SHAPEFILE_SALIDA, engine="pyogrio")
    print("Done.")
