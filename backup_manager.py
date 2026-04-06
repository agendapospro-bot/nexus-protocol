import shutil
import os
from datetime import datetime

def create_backup():
    source_dir = 'workspace'
    # Nome base do backup (shutil adiciona .zip automaticamente se usarmos make_archive)
    backup_name = 'AgendaPost_V1'
    
    print(f"--- 📦 Antigravity Backup Manager v1.0 ---")
    
    if not os.path.exists(source_dir):
        print(f"ERROR: La carpeta '{source_dir}' no existe. Abortando backup.")
        return

    try:
        print(f"Comprimiendo activos de '{source_dir}'...")
        # create archive (zip by default if format='zip')
        archive_path = shutil.make_archive(backup_name, 'zip', source_dir)
        print(f"SUCCESSO: Backup generado en: {archive_path}")
        print(f"Estado del Proyecto: FREEZE V1.0 CONGELADO.")
    except Exception as e:
        print(f"ERROR Fatal durante el backup: {str(e)}")

if __name__ == "__main__":
    create_backup()
