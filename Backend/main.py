import config
import llm
import voice
import memory
import search
import commands
import notion_bridge
import world_monitor


# ─────────────────────────────────────────
# THINK — main reasoning with full context
# ─────────────────────────────────────────
def think(query, web_context=""):
    """Build full context and get ADVISOR's response."""
    profile = memory.build_profile_context()

    # World Monitor briefing
    wm_briefing, wm_time = world_monitor.get_briefing()

    context_parts = []
    if profile:
        context_parts.append(profile)
    if wm_briefing:
        context_parts.append(f"World intelligence (updated {wm_time}):\n{wm_briefing}")
    if web_context:
        context_parts.append(f"Web search results:\n{web_context}")

    context = "\n\n".join(context_parts)
    system_prompt = config.build_system_prompt(context)

    messages = [{'role': 'system', 'content': system_prompt}]
    messages.extend(memory.get_history())
    messages.append({'role': 'user', 'content': query})

    print("[ADVISOR] Thinking...")
    return llm.chat(messages, heavy=True)


# ─────────────────────────────────────────
# COMMAND HANDLERS
# ─────────────────────────────────────────
def handle_mode_switch(cmd):
    """Handle cloud/local mode switching."""
    if cmd["type"] == "mode":
        config.INFERENCE_MODE = cmd["value"]
        if cmd["value"] == "cloud":
            return "Online. Cloud inference active, my lord. Response times will improve."
        else:
            return "Understood. Operating on local intelligence. Slower, but sovereign."

    elif cmd["type"] == "provider":
        config.CLOUD_PROVIDER = cmd["value"]
        return f"Switching to {cmd['value'].capitalize()}, my lord."

    elif cmd["type"] == "briefing":
        briefing, updated = world_monitor.get_briefing()
        if not briefing:
            briefing = world_monitor.get_fresh_briefing()
        return briefing or "World Monitor is offline. No intelligence available, my lord."

    return None


def handle_db_command(cmd):
    """Handle personal database store/retrieve."""
    action = cmd.get("action")

    if action == "set":
        memory.store(cmd["category"], cmd["key"], cmd["value"])
        return f"Recorded under {cmd['category']}, my lord."

    elif action == "get":
        rows = memory.retrieve(cmd.get("category", "all"))
        if not rows:
            return "I hold no records in that category, my lord."
        lines = [f"{cat}: {key} — {val}" for cat, key, val in rows]
        return "Here is what I hold, my lord. " + ". ".join(lines)

    return None


def handle_notion_command(cmd):
    """Handle Notion read/search (read-only)."""
    action = cmd.get("action")

    if action == "read":
        entries = notion_bridge.query()
        if isinstance(entries, list):
            if not entries:
                return "The Notion board is empty, my lord."
            names = [e.get("Name", "Untitled") for e in entries[:5]]
            return "From Notion: " + ". ".join(names) + "."
        return f"Notion access failed. {entries}"

    elif action == "search":
        results = notion_bridge.search(cmd.get("query", ""))
        if isinstance(results, list) and results:
            return "Notion returns: " + ", ".join(results) + "."
        return "Nothing found in the Notion archives, my lord."

    return None


# ─────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────
def main():
    print("=" * 50)
    print("  ADVISOR — Personal Intelligence Construct")
    print(f"  Mode: {config.INFERENCE_MODE} ({config.CLOUD_PROVIDER})")
    print(f"  Local: {config.LOCAL_MODEL_HEAVY} / {config.LOCAL_MODEL_LIGHT}")
    print(f"  Notion: {'configured' if notion_bridge.is_configured() else 'not configured'}")
    print("=" * 50)

    # Start World Monitor background thread
    if world_monitor._wm_process:
        world_monitor.start_background()
    else:
        world_monitor.start_server()
        world_monitor.start_background()

    # Boot greeting
    voice.speak("Systems online. Awaiting your directives, my lord.")

    while True:
        try:
            query = voice.listen()
            if not query:
                continue

            print(f"\n[You] {query}")

            # ── 0. Keyword commands (Shutdown) ──
            kw_cmd = commands.detect_shutdown_command(query)
            if kw_cmd == True:
                print("\nShutting down...")
                if world_monitor._wm_process:
                    world_monitor._wm_process.terminate()
                voice.speak("Acknowledged. Shutting down, my lord.")
                break

            # ── 1. Keyword commands (mode switch, briefing) ──
            kw_cmd = commands.detect_keyword_command(query)
            if kw_cmd:
                response = handle_mode_switch(kw_cmd)
                if response:
                    memory.add_to_history('user', query)
                    memory.add_to_history('assistant', response)
                    voice.speak(response)
                    continue

            # ── 2. Personal database commands ──
            db_cmd = commands.detect_db_command(query)
            if db_cmd:
                response = handle_db_command(db_cmd)
                if response:
                    memory.add_to_history('user', query)
                    memory.add_to_history('assistant', response)
                    voice.speak(response)
                    continue

            # ── 3. Notion commands ──
            if notion_bridge.is_configured():
                notion_cmd = commands.detect_notion_command(query)
                if notion_cmd:
                    response = handle_notion_command(notion_cmd)
                    if response:
                        memory.add_to_history('user', query)
                        memory.add_to_history('assistant', response)
                        voice.speak(response)
                        continue

            # ── 4. Web search if needed ──
            web_context = ""
            if search.needs_search(query):
                web_context = search.web_search(query)

            # ── 5. Standard query → ADVISOR thinks ──
            answer = think(query, web_context)

            memory.add_to_history('user', query)
            memory.add_to_history('assistant', answer)
            voice.speak(answer)

        except KeyboardInterrupt:
            print("\nShutting down...")
            if world_monitor._wm_process:
                world_monitor._wm_process.terminate()
            voice.speak("Acknowledged. Shutting down, my lord.")
            break
        except Exception as e:
            print(f"[Error] {e}")
            voice.speak("Systems error detected. Please advise.")


if __name__ == "__main__":
    main()
