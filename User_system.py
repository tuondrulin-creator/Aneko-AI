"""
user_system.py — Jednoduchý uživatelský systém pro Aneko AI

Každý uživatel má:
  - username (unikátní ID)
  - display_name (zobrazované jméno)
  - role: "developer" nebo "user"
  - pinned_facts: seznam faktů které Aneko ví o uživateli

Uživatelé a jejich fakta se ukládají do users/ složky jako JSON soubory.
Developer účet dostane do system promptu info že mluví se svým tvůrcem.

Použití:
  from user_system import UserSystem
  users = UserSystem()
  users.create_user("ondra", "Ondra", role="developer")
  users.add_fact("ondra", "Likes cats and foxgirls")
  prompt_injection = users.get_prompt_injection("ondra")
"""

import json
import os
from datetime import datetime


# ---------------------------------------------------------------------------
# Výchozí složka pro uložení uživatelů (vedle ostatních dat projektu)
# ---------------------------------------------------------------------------
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_DIR = os.path.join(_BASE_DIR, "users")
os.makedirs(USERS_DIR, exist_ok=True)


class UserSystem:
    """Spravuje uživatelské účty a per-user pinned facts."""

    def __init__(self, users_dir: str = USERS_DIR):
        self.users_dir = users_dir
        os.makedirs(self.users_dir, exist_ok=True)

    # ── Cesty ──────────────────────────────────────────────────────────
    def _user_path(self, username: str) -> str:
        """Vrátí cestu k JSON souboru uživatele."""
        safe = username.lower().strip().replace(" ", "_")
        return os.path.join(self.users_dir, f"{safe}.json")

    # ── CRUD uživatelů ─────────────────────────────────────────────────
    def user_exists(self, username: str) -> bool:
        return os.path.isfile(self._user_path(username))

    def create_user(self, username: str, display_name: str = "",
                    role: str = "user") -> dict:
        """
        Vytvoří nového uživatele. Role může být 'developer' nebo 'user'.
        Vrátí slovník uživatele.
        """
        username = username.lower().strip().replace(" ", "_")
        if not username:
            raise ValueError("Username nesmí být prázdné")
        if self.user_exists(username):
            raise ValueError(f"Uživatel '{username}' už existuje")
        if role not in ("developer", "user"):
            role = "user"

        user_data = {
            "username": username,
            "display_name": display_name or username,
            "role": role,
            "pinned_facts": [],
            "created": datetime.now().isoformat(),
            "last_seen": datetime.now().isoformat(),
        }
        self._save_user(username, user_data)
        print(f"[Users] Vytvořen uživatel: {username} (role={role})")
        return user_data

    def get_user(self, username: str) -> dict | None:
        """Načte data uživatele. Vrátí None pokud neexistuje."""
        path = self._user_path(username)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[Users] Chyba čtení {path}: {e}")
            return None

    def update_user(self, username: str, display_name: str = None,
                    role: str = None) -> dict | None:
        """Aktualizuje display_name a/nebo roli uživatele."""
        user = self.get_user(username)
        if user is None:
            return None
        if display_name is not None:
            user["display_name"] = display_name
        if role is not None and role in ("developer", "user"):
            user["role"] = role
        self._save_user(username, user)
        return user

    def delete_user(self, username: str) -> bool:
        """Smaže uživatele a všechna jeho data."""
        path = self._user_path(username)
        if os.path.isfile(path):
            os.remove(path)
            print(f"[Users] Smazán uživatel: {username}")
            return True
        return False

    def list_users(self) -> list[dict]:
        """Vrátí seznam všech uživatelů (bez pinned_facts pro přehled)."""
        users = []
        for fname in os.listdir(self.users_dir):
            if not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.users_dir, fname), "r",
                          encoding="utf-8") as f:
                    data = json.load(f)
                users.append({
                    "username": data.get("username", fname[:-5]),
                    "display_name": data.get("display_name", ""),
                    "role": data.get("role", "user"),
                    "fact_count": len(data.get("pinned_facts", [])),
                    "last_seen": data.get("last_seen", ""),
                })
            except Exception:
                pass
        return sorted(users, key=lambda u: u["username"])

    def touch_last_seen(self, username: str):
        """Aktualizuje last_seen timestamp."""
        user = self.get_user(username)
        if user:
            user["last_seen"] = datetime.now().isoformat()
            self._save_user(username, user)

    # ── Pinned Facts ───────────────────────────────────────────────────
    def get_facts(self, username: str) -> list[str]:
        """Vrátí seznam pinned facts pro uživatele."""
        user = self.get_user(username)
        if user is None:
            return []
        return user.get("pinned_facts", [])

    def set_facts(self, username: str, facts: list[str]) -> bool:
        """Nahradí celý seznam faktů (pro hromadnou editaci z WebUI)."""
        user = self.get_user(username)
        if user is None:
            return False
        # Odstraň prázdné řádky, oříznuj whitespace
        user["pinned_facts"] = [f.strip() for f in facts if f.strip()]
        self._save_user(username, user)
        print(f"[Users] Fakta uživatele {username} aktualizována "
              f"({len(user['pinned_facts'])} faktů)")
        return True

    def add_fact(self, username: str, fact: str) -> bool:
        """Přidá jeden fakt."""
        user = self.get_user(username)
        if user is None:
            return False
        fact = fact.strip()
        if not fact:
            return False
        if "pinned_facts" not in user:
            user["pinned_facts"] = []
        user["pinned_facts"].append(fact)
        self._save_user(username, user)
        return True

    def remove_fact(self, username: str, index: int) -> bool:
        """Odstraní fakt podle indexu."""
        user = self.get_user(username)
        if user is None:
            return False
        facts = user.get("pinned_facts", [])
        if 0 <= index < len(facts):
            removed = facts.pop(index)
            self._save_user(username, user)
            print(f"[Users] Odstraněn fakt #{index} uživatele {username}: "
                  f"{removed[:50]}")
            return True
        return False

    def edit_fact(self, username: str, index: int, new_text: str) -> bool:
        """Upraví fakt na daném indexu."""
        user = self.get_user(username)
        if user is None:
            return False
        facts = user.get("pinned_facts", [])
        new_text = new_text.strip()
        if 0 <= index < len(facts) and new_text:
            facts[index] = new_text
            self._save_user(username, user)
            return True
        return False

    # ── System Prompt Injection ────────────────────────────────────────
    def get_prompt_injection(self, username: str) -> str:
        """
        Sestaví blok textu který se vloží do system promptu.
        Obsahuje informace o uživateli a jeho pinned facts.
        Developer účet dostane navíc info že je tvůrce Aneko.
        """
        user = self.get_user(username)
        if user is None:
            return ""

        parts = []
        display = user.get("display_name", username)
        role = user.get("role", "user")

        # ── Developer (big boss) přívětivé intro ──
        if role == "developer":
            parts.append(
                f"\n[User Context] You are currently talking to {display} "
                f"(username: {username}). "
                f"{display} is your CREATOR and DEVELOPER — your big boss "
                f"who built you and maintains your code. "
                f"Treat them with special familiarity and affection — "
                f"they're the one who brought you to life! "
                f"You can be more casual, playful, and show that you "
                f"appreciate them. If they ask about your code or internals, "
                f"be open and helpful."
            )
        else:
            parts.append(
                f"\n[User Context] You are currently talking to {display} "
                f"(username: {username})."
            )

        # ── Pinned Facts ──
        facts = user.get("pinned_facts", [])
        if facts:
            parts.append(
                f"\n[Pinned Facts about {display}] "
                f"These are things you know and remember about this user. "
                f"Use this knowledge naturally in conversation — "
                f"don't list them robotically, weave them in when relevant:"
            )
            for i, fact in enumerate(facts, 1):
                parts.append(f"  {i}. {fact}")

        return "\n".join(parts)

    # ── Interní helper ─────────────────────────────────────────────────
    def _save_user(self, username: str, data: dict):
        """Zapíše data uživatele na disk."""
        path = self._user_path(username)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)