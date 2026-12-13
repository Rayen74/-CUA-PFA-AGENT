import time

from cua.platforms.base import EmergencyStopError
from cua.platforms.windows.adapter import WindowsDesktopAdapter


def main() -> None:
    adapter = WindowsDesktopAdapter()
    print("Ne touchez ni à la souris ni au clavier...")
    time.sleep(2)

    try:
        # 1. Ouvrir le Bloc-notes
        adapter.press_key("win")
        time.sleep(1)
        adapter.type_text("notepad")
        time.sleep(1)
        adapter.press_key("enter")
        time.sleep(3)

        # 2. Créer un nouveau fichier
        adapter.hotkey("ctrl", "n")
        time.sleep(1)

        # 3. Saisir le contenu
        adapter.type_text(
            "Bonjour été à ça € \U0001F680\n"
            "Ligne 2\taprès tabulation\n" + "abc " * 40
        )
        time.sleep(1)

        # 4. Enregistrer sous un nom unique
        adapter.hotkey("ctrl", "s")
        time.sleep(2)
        adapter.type_text(f"essai_{int(time.time())}.txt")
        time.sleep(1)
        adapter.press_key("enter")

        print("Terminé")
    except EmergencyStopError:
        print("Arrêt d'urgence déclenché.")


if __name__ == "__main__":
    main()