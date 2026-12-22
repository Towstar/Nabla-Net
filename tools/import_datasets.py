"""Maintainer utility. Default verification never accesses the network."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"
MANIFEST = DATA / "manifest.json"
UCI = "https://archive.ics.uci.edu/static/public/"
SOURCES = {
    "power_plant.csv": ("power.zip", UCI + "294/combined%2Bcycle%2Bpower%2Bplant.zip",
                        "CCPP/Folds5x2_pp.xlsx", "Sheet1", "First worksheet, original numeric XML strings, header and LF"),
    "letter-recognition.data": ("letters.zip", UCI + "59/letter%2Brecognition.zip",
                                "letter-recognition.data", None, "Unmodified label-first member bytes"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def power_csv(source):
    with ZipFile(BytesIO(source)) as workbook:
        def xml(member):
            return ET.fromstring(workbook.read("xl/" + member))

        sheets = xml("workbook.xml").findall("{*}sheets/{*}sheet")
        require(len(sheets) == 5 and sheets[0].get("name") == "Sheet1", "Unexpected worksheet order")
        rel_id = sheets[0].get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        rel = xml("_rels/workbook.xml.rels").find(f"{{*}}Relationship[@Id='{rel_id}']")
        require(rel is not None and rel.get("Target") == "worksheets/sheet1.xml", "Unexpected sheet target")
        labels = [s.text for s in xml("sharedStrings.xml").findall("{*}si/{*}t")]
        rows = xml("worksheets/sheet1.xml").findall("{*}sheetData/{*}row")
        require(len(rows) == 9569, "Expected a header and 9568 observations")
        lines = []
        for i, row in enumerate(rows, 1):
            cells = row.findall("{*}c")
            require([c.get("r") for c in cells] == [f"{k}{i}" for k in "ABCDE"], f"Cell order at row {i}")
            require(all(c.find("{*}f") is None for c in cells), f"Formula in row {i}")
            fields = [c.findtext("{*}v", "") for c in cells]
            if i == 1:
                require(all(c.get("t") == "s" for c in cells), "Expected shared-string headers")
                fields = [labels[int(v)] for v in fields]
                require(fields == ["AT", "V", "AP", "RH", "PE"], "Unexpected columns")
            else:
                require(all(c.get("t", "n") == "n" for c in cells), f"Non-numeric cell in row {i}")
                require(all(re.fullmatch(r"-?\d+(\.\d+)?([Ee][+-]?\d+)?", v)
                            and Decimal(v).is_finite() for v in fields), f"Invalid number in row {i}")
            lines.append(",".join(fields))
        require(lines[1] == "14.96,41.76,1024.07,73.17,463.26", "Unexpected first observation")
        return ("\n".join(lines) + "\n").encode("utf-8")


def letter_table(source):
    rows = source.splitlines()
    require(len(rows) == 20000 and source.count(b"\n") == 20000 and b"\r" not in source, "Letter row count or LF")
    require(all(re.fullmatch(rb"[A-Z](,(?:[0-9]|1[0-5])){16}", row) for row in rows), "Letter format")
    require(len({row[0] for row in rows}) == 26, "Expected 26 labels")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="also verify original power.zip and letters.zip in DIR")
    parser.add_argument("--download", action="store_true", help="download the two UCI archives into --archives")
    parser.add_argument("--refresh", action="store_true", help="replace canonical files and manifest from --archives")
    args = parser.parse_args()
    if (args.refresh or args.download) and not args.archives:
        parser.error("--archives DIR is required for download or refresh")
    if args.download:
        args.archives.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "datasets": {}}
    if not args.refresh:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        require(manifest["schema_version"] == 1, "Unknown schema")
    tables = {}
    for filename, (archive, url, member, sheet, conversion) in SOURCES.items():
        target = DATA / filename
        record = manifest["datasets"].get(filename, {})
        if args.archives:
            path = args.archives / archive
            if args.download:
                with urlopen(url, timeout=60) as response:
                    path.write_bytes(response.read())
            raw = path.read_bytes()
            with ZipFile(BytesIO(raw)) as zipped:
                member_data = zipped.read(member)
            table = power_csv(member_data) if sheet else letter_table(member_data)
            metadata = dict(url=url, archive=url.split("/")[-1], source=fingerprint(raw),
                            member=member, member_data=fingerprint(member_data), worksheet=sheet,
                            conversion=conversion, packaged=fingerprint(table))
            if args.refresh:
                metadata["retrieved_utc"] = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).date().isoformat()
                manifest["datasets"][filename] = metadata
                tables[target] = table
            else:
                require(all(record.get(k) == v for k, v in metadata.items()), f"Source mismatch for {filename}")
                require(table == target.read_bytes(), f"Conversion mismatch for {filename}")
        if not args.refresh:
            require(fingerprint(target.read_bytes()) == record["packaged"], f"Checksum mismatch for {filename}")
        print(filename, manifest["datasets"][filename]["packaged"])
    if args.refresh:
        DATA.mkdir(exist_ok=True)
        for path, data in tables.items():
            path.write_bytes(data)
        MANIFEST.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
