"""Build and import the installable runtime outside the repository, without downloads."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from backend.atomic_io import write_json
from research.reproduction_io import now

ROOT = Path(__file__).resolve().parents[1]


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, encoding='utf-8',
                            errors='replace', timeout=60)
    if result.returncode:
        raise RuntimeError(result.stdout[-3000:] + result.stderr[-3000:])
    return result.stdout


def main():
    with tempfile.TemporaryDirectory(prefix='nlp-wheel-verification-') as name:
        folder = Path(name)
        for package in ('backend', 'research'):
            (folder / package).mkdir()
            for path in (ROOT / package).glob('*.py'):
                shutil.copy2(path, folder / package / path.name)
        shutil.copy2(ROOT / 'pyproject.toml', folder / 'pyproject.toml')
        run([sys.executable, '-m', 'pip', 'wheel', '.', '--no-deps', '--no-build-isolation', '--no-index', '-w', 'dist'], folder)
        wheel = next((folder / 'dist').glob('*.whl'))
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
        assert 'backend/main.py' in names and 'research/local_reproduction_client_v2.py' in names
        assert 'research/course_bridge_rules.py' in names
        site = folder / 'installed'
        run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', '--target', str(site), str(wheel)], folder)
        code = '''import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import backend.main as main
import research.local_reproduction_client_v2 as client
from backend.config import Settings
from fastapi.testclient import TestClient
settings=Settings(root=Path(sys.argv[2]),data_dir=Path(sys.argv[2])/'data')
settings.enabled=settings.course_demo_enabled=settings.embed_enabled=False
with TestClient(main.create_app(settings)) as http:
    response=http.get('/api/health')
    assert response.status_code==200,response.text
assert Path(main.__file__).is_relative_to(Path(sys.argv[1]))
assert Path(client.__file__).is_relative_to(Path(sys.argv[1]))
print(json.dumps({'runtime_import':True,'research_import':True,'isolated_health':response.status_code}))
'''
        output = run([sys.executable, '-I', '-X', 'utf8', '-c', code, str(site), str(folder / 'empty-project')], folder)
        data = {'at': now(), 'wheel': wheel.name, 'package_files': len(names),
                'network_downloads': 0, 'result': json.loads(output.strip().splitlines()[-1])}
    write_json(ROOT / 'research/current_gap_fixes/wheel-verification.json', data)
    print(json.dumps(data, ensure_ascii=False))


if __name__ == '__main__':
    main()
