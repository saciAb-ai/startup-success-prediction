"""Captures d'écran de l'application Streamlit (docs/rapport/captures/), pour le README et le rapport.

Prérequis : l'application tourne en local, par exemple
``streamlit run src/app.py --server.port 8502 --server.headless true``,
et Chromium + chromedriver + selenium sont installés.

Usage ::

    python docs/rapport/make_screenshots.py [http://127.0.0.1:8502] [--models]
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as ec
from selenium.webdriver.support.ui import WebDriverWait

URL = next((arg for arg in sys.argv[1:] if arg.startswith("http")), "http://127.0.0.1:8502")
OUT = Path(__file__).resolve().parent / "captures"
WIDTH, HEIGHT = 1500, 1000


def wait_idle(driver, timeout: int = 180) -> None:
    """Attend que Streamlit ait fini de calculer (plus d'indicateur « Running »)."""
    time.sleep(2)
    end = time.time() + timeout
    while time.time() < end:
        running = driver.find_elements(By.CSS_SELECTOR, '[data-testid="stStatusWidget"]')
        if not running or not any(element.is_displayed() for element in running):
            break
        time.sleep(1)
    time.sleep(3)


def click_text(driver, text: str, scope: str = "") -> None:
    xpath = f"{scope}//*[normalize-space(text())={text!r}]"
    element = WebDriverWait(driver, 60).until(ec.element_to_be_clickable((By.XPATH, xpath)))
    driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
    element.click()
    wait_idle(driver)


def click_tab(driver, label: str) -> None:
    tabs = driver.find_elements(By.CSS_SELECTOR, '[role="tab"]')
    for tab in tabs:
        if label in tab.text:
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", tab)
            tab.click()
            wait_idle(driver)
            driver.execute_script("window.scrollTo(0, 0);")
            return
    raise RuntimeError(f"Onglet introuvable : {label}")


def scroll_to_text(driver, text: str, offset: int = -80) -> None:
    element = driver.find_element(By.XPATH, f"//*[contains(text(), {text!r})]")
    driver.execute_script("arguments[0].scrollIntoView(true); window.scrollBy(0, arguments[1]);", element, offset)
    time.sleep(2)


def shot(driver, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    driver.save_screenshot(str(OUT / f"{name}.png"))
    print("capture", name)


def main() -> int:
    options = webdriver.ChromeOptions()
    for argument in ("--headless=new", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
                     f"--window-size={WIDTH},{HEIGHT}", "--lang=fr-FR", "--force-device-scale-factor=1",
                     f"--user-data-dir={tempfile.mkdtemp(prefix='captures-')}"):
        options.add_argument(argument)
    if Path("/usr/bin/chromium").exists():  # même version que /usr/bin/chromedriver
        options.binary_location = "/usr/bin/chromium"
    service = webdriver.ChromeService("/usr/bin/chromedriver") if Path("/usr/bin/chromedriver").exists() else None
    driver = webdriver.Chrome(options=options, service=service)
    try:
        driver.get(URL)
        WebDriverWait(driver, 180).until(ec.presence_of_element_located((By.CSS_SELECTOR, '[role="tab"]')))
        wait_idle(driver)
        sidebar = '//*[@data-testid="stSidebar"]'
        if "--models" in sys.argv:  # seulement la page des modèles
            return capture_models(driver, sidebar)
        shot(driver, "eda_vue_ensemble")
        click_tab(driver, "Qualité des données")
        shot(driver, "eda_qualite")
        click_tab(driver, "Tests statistiques")
        scroll_to_text(driver, "5. Tests complémentaires")
        shot(driver, "eda_tests")
        click_tab(driver, "Survie")
        shot(driver, "eda_survie")

        click_text(driver, "Analyse de profil", sidebar)
        click_text(driver, "Analyser ce profil")
        scroll_to_text(driver, "Résultat")
        shot(driver, "profil")

        capture_models(driver, sidebar)
    finally:
        driver.quit()
    return 0


def example_csv() -> Path:
    """300 startups à issue connue tirées du CSV canonique (fichier temporaire, jamais versionné)."""
    import pandas as pd

    root = Path(__file__).resolve().parents[2]
    raw = pd.read_csv(root / "data" / "raw" / "startup_data.csv", dtype=str, keep_default_na=False)
    sample = raw[raw["status"].isin(["ipo", "acquired", "closed"])].sample(300, random_state=7)
    path = Path(tempfile.mkdtemp(prefix="lot-")) / "exemple_lot.csv"
    sample.to_csv(path, index=False)
    return path


def capture_models(driver, sidebar: str) -> int:
    """Page « Modèles et prédictions par lot » : benchmark, puis prédiction d'un CSV d'exemple."""
    click_text(driver, "Modèles et prédictions par lot", sidebar)
    shot(driver, "modeles_benchmark")
    click_tab(driver, "Prédiction par lot")
    upload = driver.find_element(By.CSS_SELECTOR, 'input[type="file"]')
    upload.send_keys(str(example_csv()))
    wait_idle(driver)
    scroll_to_text(driver, "Startups prédites", offset=-150)
    shot(driver, "modeles_lot")
    return 0


if __name__ == "__main__":
    sys.exit(main())
