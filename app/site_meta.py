"""On-screen credits for ZF-Tracker.

Replace `citation` after the manuscript is accepted. Keep `version` and
`last_updated` in this module so the About modal and footer stay in sync.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SiteMeta:
    app_name: str = "ZF-Tracker"
    tagline: str = "Behavioral Analysis Platform for Small Laboratory Fish"
    developer: str = "PERSOL TEMPSTAFF CO., LTD."
    programmer: str = "Ion Yasuki"
    attribution: str = "Mie University Zebrafish Research Center"
    host: str = "Zebra Innovate LLC"
    copyright_holder: str = "Mie University"
    # Source code and documentation (user manual) carry different licenses.
    code_license_name: str = "MIT License"
    code_license_url: str = "https://opensource.org/license/mit"
    docs_license_name: str = "CC BY 4.0"
    docs_license_url: str = "https://creativecommons.org/licenses/by/4.0/"
    contact_email: str = "shimada.yasuhito@mie-u.ac.jp"
    copyright_year: int = 2026
    citation: str = "A manuscript describing this application is in preparation."
    version: str = "1.0.0"
    last_updated: str = "2026-11-10"
    # User manual PDFs under static/manual/, supplied by the Mie University Zebrafish Research Center.
    manual_version: str = "3.9"
    manual_ja_url: str = "/static/manual/ZF-Tracker_User_Manual_v3.9_JA.pdf"
    manual_en_url: str = "/static/manual/ZF-Tracker_User_Manual_v3.9_EN.pdf"


SITE = SiteMeta()
