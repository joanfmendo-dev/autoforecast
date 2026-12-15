import sqlite3
from pathlib import Path

import pandas as pd


class MySQLtools:
    """
    Ejecuta queries SQL sobre un CSV usando pandas + SQLite (en memoria).
    El CSV se expone como una tabla llamada `data` (configurable).
    """

    def __init__(self, database: str, table_name: str = "data", **read_csv_kwargs):
        self.database = Path(database)
        self.table_name = table_name

        if not self.database.exists():
            raise FileNotFoundError(f"No se encontró el archivo: {self.database}")

        # Lectura del CSV con pandas
        df = pd.read_csv(self.database, **read_csv_kwargs)

        # Base de datos SQLite en memoria y carga de la tabla
        self.con = sqlite3.connect(":memory:")
        df.to_sql(self.table_name, self.con, index=False, if_exists="replace")

    def read_mysql_df(self, query: str) -> pd.DataFrame:
        """Ejecuta el query y devuelve un DataFrame de pandas."""
        return pd.read_sql_query(query, self.con)

    def close(self):
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()