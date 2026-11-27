"""
Drug Identifier and Molecular Structure Mapping Pipeline (V3 Real).
High-speed batch mapper: DrugBank IDs -> PubChem SIDs/CIDs -> Canonical SMILES & Titles.
"""

import os
import sys
import json
import time
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CACHE_PATH = os.path.join(PROJECT_ROOT, "data/v3_real/drug_structures_cache.json")


def load_cached_structures() -> Dict[str, Dict[str, Any]]:
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cached_structures(cache: Dict[str, Dict[str, Any]]):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def batch_map_drugbank_ids(db_ids: List[str], chunk_size: int = 50) -> Dict[str, Dict[str, Any]]:
    cache = load_cached_structures()
    missing_ids = [d for d in db_ids if d not in cache or not cache[d].get("smiles")]
    print(f"Total drugs: {len(db_ids)}. Found in cache: {len(db_ids) - len(missing_ids)}. Querying PubChem for {len(missing_ids)} missing drugs...")

    if not missing_ids:
        return {d: cache[d] for d in db_ids if d in cache}

    # 1. For missing IDs, fetch SIDs and CIDs in chunks
    db_to_cid = {}
    db_to_name = {}

    for i in range(0, len(missing_ids), chunk_size):
        chunk = missing_ids[i:i + chunk_size]
        joined = ",".join(chunk)
        url_cids = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/substance/sourceid/DrugBank/{joined}/cids/JSON"
        url_syns = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/substance/sourceid/DrugBank/{joined}/synonyms/JSON"
        
        req_cids = urllib.request.Request(url_cids, headers={"User-Agent": "BioSNAP-Batch/1.0"})
        req_syns = urllib.request.Request(url_syns, headers={"User-Agent": "BioSNAP-Batch/1.0"})

        sid_to_cid = {}
        sid_to_db = {}
        sid_to_name = {}

        try:
            with urllib.request.urlopen(req_cids, timeout=15) as r:
                data_cids = json.loads(r.read().decode("utf-8"))
                for item in data_cids.get("InformationList", {}).get("Information", []):
                    sid = item.get("SID")
                    cids = item.get("CID", [])
                    if sid and cids:
                        sid_to_cid[sid] = int(cids[0])
        except Exception as e:
            print(f"Warning on CID chunk {i}: {e}")

        time.sleep(0.2)

        try:
            with urllib.request.urlopen(req_syns, timeout=15) as r:
                data_syns = json.loads(r.read().decode("utf-8"))
                for item in data_syns.get("InformationList", {}).get("Information", []):
                    sid = item.get("SID")
                    syns = item.get("Synonym", [])
                    # Find which DrugBank ID this SID belongs to
                    matched_db = None
                    for s in syns:
                        if s in chunk:
                            matched_db = s
                            break
                    if matched_db:
                        sid_to_db[sid] = matched_db
                        name = syns[0] if syns else matched_db
                        sid_to_name[sid] = name
        except Exception as e:
            print(f"Warning on Synonym chunk {i}: {e}")

        # Pair up db_id with cid and name
        for sid, db_id in sid_to_db.items():
            if sid in sid_to_cid:
                db_to_cid[db_id] = sid_to_cid[sid]
                db_to_name[db_id] = sid_to_name.get(sid, db_id)

        print(f"Processed chunk {i}-{i+len(chunk)}: Mapped {len(db_to_cid)} / {len(missing_ids)} to CIDs so far...")
        time.sleep(0.3)

    # 2. Batch fetch SMILES for all found CIDs
    unique_cids = list(set(db_to_cid.values()))
    print(f"Querying molecular structures for {len(unique_cids)} CIDs...")
    cid_to_smiles = {}
    cid_chunk_size = 100

    for i in range(0, len(unique_cids), cid_chunk_size):
        chunk_cids = unique_cids[i:i + cid_chunk_size]
        cid_str = ",".join(str(c) for c in chunk_cids)
        url_props = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid_str}/property/CanonicalSMILES,ConnectivitySMILES,Title/JSON"
        req = urllib.request.Request(url_props, headers={"User-Agent": "BioSNAP-Props/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                data_props = json.loads(r.read().decode("utf-8"))
                for p in data_props.get("PropertyTable", {}).get("Properties", []):
                    cid = p.get("CID")
                    smiles = p.get("CanonicalSMILES") or p.get("ConnectivitySMILES")
                    if cid and smiles:
                        cid_to_smiles[cid] = {"smiles": smiles, "title": p.get("Title")}
        except Exception as e:
            print(f"Warning on Props chunk {i}: {e}")
        time.sleep(0.2)

    # 3. Assemble and save cache
    for db_id, cid in db_to_cid.items():
        if cid in cid_to_smiles:
            cache[db_id] = {
                "id": db_id,
                "name": cid_to_smiles[cid]["title"] or db_to_name.get(db_id, db_id),
                "smiles": cid_to_smiles[cid]["smiles"],
                "cid": cid
            }

    save_cached_structures(cache)
    print(f"Cached {len(cache)} total drug structures.")
    return {d: cache[d] for d in db_ids if d in cache and cache[d].get("smiles")}


if __name__ == "__main__":
    tsv_path = os.path.join(PROJECT_ROOT, "data/v3_real/ChCh-Miner.tsv")
    import pandas as pd
    from collections import Counter
    df = pd.read_csv(tsv_path, sep="\t", comment="#", header=None, names=["Drug1", "Drug2"])
    degree = Counter(list(df["Drug1"]) + list(df["Drug2"]))
    top_350 = [d for d, _ in degree.most_common(350)]
    mapped = batch_map_drugbank_ids(top_350, chunk_size=50)
    print(f"Done! Mapped {len(mapped)} / {len(top_350)} drugs to authentic canonical SMILES.")
