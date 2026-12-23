"""Create a small, FAKE dataset in the same format as the real NHS files.

All names, codes and numbers are made up

Numbers come from numpy (random but repeatable); realistic-looking practice names and
postcodes come from Faker
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

rng = np.random.default_rng(42)  # fixed "seed" = the same fake numbers every time
fake = Faker("en_GB")  # UK-style names and postcodes
Faker.seed(42)  # the same fake names every time too

# 3 made-up ICBs (Integrated Care Boards = the NHS areas that pay for prescriptions)
ICBS = [
    ("QZA", "NHS Sample North ICB"),
    ("QZB", "NHS Sample Midlands ICB"),
    ("QZC", "NHS Sample South ICB"),
]

# Each medicine as: (generic BNF code, branded BNF code, name, generic £/tablet, brand £/tablet)
MEDICINES = [
    ("0212000B0AAABAB", "0212000B0BBABAB", "Atorvastatin 20mg tablets", 0.03, 0.45),
    ("0205051R0AAAAAA", "0205051R0BBAAAA", "Ramipril 5mg capsules", 0.04, 0.30),
    ("0103050P0AAAAAA", "0103050P0BBAAAA", "Omeprazole 20mg capsules", 0.05, 0.60),
    ("0601022B0AAABAB", "0601022B0BCABAB", "Metformin 500mg tablets", 0.02, 0.15),
    ("0403030Q0AAAAAA", "0403030Q0BBAAAA", "Sertraline 50mg tablets", 0.04, 0.55),
    ("0206020A0AAAAAA", "0206020A0BBAAAA", "Amlodipine 5mg tablets", 0.02, 0.25),
    # On the exclusion list (prescribe by brand) - should NOT show a saving
    ("0408010G0AAABAB", "0408010G0BBABAB", "Lamotrigine 100mg tablets", 0.05, 0.80),
    # Modified release - also excluded by default
    ("0602010V0AAAAAA", "0602010V0BBAAAA", "Nifedipine 30mg m/r tablets", 0.10, 0.50),
]

# 5-year age bands like the real file: 0_4, 5_9, ... 90_94, 95+
AGE_BANDS = [f"{a}_{a + 4}" for a in range(0, 95, 5)] + ["95+"]
OLDER_BANDS = AGE_BANDS[13:]  # 65_69 and above

# Endings that real GP practice names use
PRACTICE_TYPES = ["SURGERY", "MEDICAL CENTRE", "HEALTH CENTRE", "MEDICAL PRACTICE"]


def make_imd(n_areas: int = 400) -> pd.DataFrame:
    """Fake deprivation file: one row per neighbourhood (LSOA) with an IMD score."""
    codes = [f"E0109{i:04d}" for i in range(n_areas)]  # E01090000, E01090001, ...
    return pd.DataFrame(
        {
            "LSOA code (2021)": codes,
            # A random score between 2 (least deprived) and 70 (most deprived)
            "Index of Multiple Deprivation (IMD) Score": rng.uniform(2, 70, n_areas).round(2),
        }
    )


def make(out: Path, month: str = "2025-09", n_practices: int = 90) -> None:
    """Build all four fake files (prescribing, patients by age, patients by LSOA, IMD)."""
    imd = make_imd()
    # Empty lists that fill up with one dictionary per row, then become tables at the end
    prescribing_rows, age_rows, lsoa_rows = [], [], []

    for p in range(n_practices):
        icb_code, icb_name = ICBS[p % 3]  # spread practices evenly across the 3 ICBs
        code = f"Z{p:05d}"  # Z00000, Z00001, ... ("Z" = clearly fake)
        # e.g. "SAMPLE HOLLAND MEDICAL CENTRE" - realistic, but "SAMPLE" marks it as fake
        name = f"SAMPLE {fake.last_name().upper()} {PRACTICE_TYPES[p % 4]}"
        postcode = fake.postcode()  # a UK-format postcode, e.g. "LS1 4AP"
        list_size = int(rng.integers(1500, 18000))  # registered patients
        pct_65 = rng.uniform(8, 30)  # % of patients aged 65+

        # --- Where patients live: 5 random neighbourhoods, equal numbers in each ---
        areas = imd.sample(5, random_state=p)
        for lsoa in areas["LSOA code (2021)"]:
            lsoa_rows.append(
                {
                    "PRACTICE_CODE": code,
                    "PRACTICE_NAME": name,
                    "LSOA_CODE": lsoa,
                    "SEX": "ALL",
                    "NUMBER_OF_PATIENTS": list_size // 5,
                }
            )
        # The practice's deprivation = the average score of the areas its patients live in
        practice_imd = areas["Index of Multiple Deprivation (IMD) Score"].mean()

        # --- Patients by age band (split evenly between MALE and FEMALE) ---
        for band in AGE_BANDS:
            # Share of the list in this band: older bands split pct_65, the rest split the remainder
            if band in OLDER_BANDS:
                share = pct_65 / 100 / len(OLDER_BANDS)
            else:
                share = (1 - pct_65 / 100) / (len(AGE_BANDS) - len(OLDER_BANDS))
            for sex in ("MALE", "FEMALE"):
                age_rows.append(
                    {
                        "ORG_TYPE": "GP",
                        "ORG_CODE": code,
                        "SEX": sex,
                        "AGE_GROUP_5": band,
                        "NUMBER_OF_PATIENTS": int(list_size * share / 2),  # half male, half female
                        "EXTRACT_DATE": "01OCT2025",
                    }
                )

        # --- Prescribing ---
        # Like real life: more deprivation and more older patients -> more prescriptions
        items_per_medicine = list_size / 1000 * (60 + 1.2 * practice_imd + 2 * pct_65)
        brand_share = rng.choice([0.0, 0.02, 0.05, 0.3])  # most practices rarely use brands

        # Every practice prescribes every medicine: mostly generic, some branded
        for generic_code, brand_code, desc, generic_price, brand_price in MEDICINES:
            total_items = int(items_per_medicine * rng.uniform(0.5, 1.2))  # add some randomness
            brand_items = int(total_items * brand_share)
            # Write two rows: one for the generic version and one for the brand
            for bnf, items, price, label in [
                (generic_code, total_items - brand_items, generic_price, desc),
                (brand_code, brand_items, brand_price, desc + " (Brand)"),
            ]:
                if items == 0:
                    continue  # no row if nothing was prescribed (the real file does the same)
                tablets = items * 28  # one 28-day pack per item
                cost = round(tablets * price, 2)
                prescribing_rows.append(
                    {
                        "YEAR_MONTH": month.replace("-", ""),  # "2025-09" -> "202509"
                        "ICB_CODE": icb_code,
                        "ICB_NAME": icb_name,
                        "PCO_CODE": icb_code + "X",
                        "PCO_NAME": icb_name + " - SUB",
                        "PRACTICE_CODE": code,
                        "PRACTICE_NAME": name,
                        "POSTCODE": postcode,
                        "BNF_CHEMICAL_SUBSTANCE": bnf[:9],
                        "CHEMICAL_SUBSTANCE_BNF_DESCR": desc.split()[0],
                        "BNF_CODE": bnf,
                        "BNF_DESCRIPTION": label,
                        "SNOMED_CODE": "",
                        "ITEMS": items,
                        "TOTAL_QUANTITY": tablets,
                        "NIC": cost,
                        "ACTUAL_COST": round(cost * 0.93, 2),  # NHS pays a bit less than list price
                    }
                )

    # --- Save the files in the same folders Dagster uses ---
    # parents=True creates any missing parent folders; exist_ok=True means no error if it exists
    (out / "epd" / month).mkdir(parents=True, exist_ok=True)
    (out / "patients" / "latest").mkdir(parents=True, exist_ok=True)
    (out / "imd").mkdir(parents=True, exist_ok=True)

    # Turn each list of rows into a table and save it (prescribing is gzipped, like the uploads)
    pd.DataFrame(prescribing_rows).to_csv(
        out / "epd" / month / "part-0000.csv.gz", index=False, compression="gzip"
    )
    pd.DataFrame(age_rows).to_csv(out / "patients" / "latest" / "practice_age.csv", index=False)
    pd.DataFrame(lsoa_rows).to_csv(out / "patients" / "latest" / "practice_lsoa.csv", index=False)
    imd.to_csv(out / "imd" / "imd2025_file7.csv", index=False)
    print(f"Sample data written to {out} ({len(prescribing_rows):,} prescribing rows)")


# Only runs when I type: python scripts/make_sample_data.py
if __name__ == "__main__":
    # Optional settings: where to write the files and which month to pretend it is
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/sample/landing")
    parser.add_argument("--month", default="2025-09")
    args = parser.parse_args()
    make(Path(args.out), args.month)
