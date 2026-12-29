"""Package the self-tested PyInstaller folder as a per-user Windows MSI (Python 3.12)."""
from pathlib import Path
import msilib as m
from msilib import schema, sequence

source = Path("dist/v0.3.1/Nonchalant").resolve()
assert (source / "Nonchalant.exe").is_file()
db = m.init_database("dist/v0.3.1/Nonchalant-0.3.1-x64.msi", schema, "Nonchalant 0.3.1",
                     "{88A68CBF-6043-4A95-A71B-AB61656625EF}", "0.3.1", "Nonchalant")
for name in sequence.tables:
    m.add_data(db, name, [r for r in getattr(sequence, name) if r[2] > 0])
m.add_data(db, "Property", [("INSTALLLEVEL", "1"), ("ARPNOMODIFY", "1")])
cab = m.CAB("Nonchalant.cab")
feature = m.Feature(db, "Main", "Nonchalant", "Private desktop monitor", 1)
root = m.Directory(db, cab, None, str(source), "TARGETDIR", "SourceDir")
local = m.Directory(db, cab, root, "", "LocalAppDataFolder", ".")
menu = m.Directory(db, cab, root, "", "ProgramMenuFolder", ".")
app = m.Directory(db, cab, local, "", "APPDIR", "NONCHA~1|Nonchalant Desktop 0.3.1")
dirs = {source: app}
for i, path in enumerate(sorted(source.rglob("*"))):
    parent = dirs[path.parent]
    if path.is_dir():
        dirs[path] = m.Directory(db, cab, parent, path.name, f"D{i}",
                                 parent.make_short(path.name) + "|" + path.name)
        continue
    if not parent.component:
        parent.start_component(feature=feature, flags=0, keyfile=path.name)
    fileid = parent.add_file(path.name)
    if path.name == "Nonchalant.exe":
        m.add_data(db, "Shortcut", [("StartMenu", menu.logical, "NONCHA~2|Nonchalant 0.3.1",
                                      parent.component, "[#" + fileid + "]", None,
                                      "Nonchalant desktop monitor", None, None, None, 1, "APPDIR")])
cab.commit(db)
print("Installer built with", cab.index, "files")
