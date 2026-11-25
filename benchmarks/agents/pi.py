"""Pi adapter (``earendil-works/pi``, npm ``@earendil-works/pi-coding-agent``).

Pi is driven in its documented one-shot mode: ``pi --print`` writes the final
assistant text to stdout and exits, and ``--mode json`` writes the JSONL event
stream instead. Both are shell-free.

Unlike Claude Code, Pi can talk to a local vLLM/SGLang server directly: its
``models.json`` accepts a provider with ``"api": "openai-completions"`` and a
``baseUrl``, which is exactly what ``benchmarks/configs/pi_models.json`` contains.
The adapter therefore never downgrades to a hosted provider silently -- if the
configured model is not an OpenAI-compatible endpoint, preflight says so.
"""
from . import container_setup
import json
import os

_CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "configs")

from .preamble import load_agent_preamble
from .base import AgentAdapter, which

#: Pin the npm release: a bare install follows ``latest``, so a version published
#: mid-campaign silently changes the agent under a running benchmark. 1.5.2 was
#: the release used by the aligned run and has not changed since 2026-11-10.
PI_NPM_VERSION = "1.5.2"


class PiAgent(AgentAdapter):
    name = "pi"
    speaks = "openai"
    install_hint = ("curl -fsSL https://pi.dev/install.sh | sh, or "
                    "npm install -g --ignore-scripts @earendil-works/pi-coding-agent "
                    "(Node >= 22.19)")

    settings = {
        "default": {},
        "json-events": {"mode": "json"},
        "trusted-project": {"approve": True},
        "read-only-tools": {"tools": "read,grep,find,ls"},
        "all-tools": {"tools": "read,bash,edit,write,grep,find,ls"},
    }

    def argv(self, prompt, model, workspace=None, container=False):
        options = self.options()
        argv = ["pi"]
        if options.get("mode") == "json":
            argv += ["--mode", "json"]
        else:
            argv += ["--print"]
        # ``--provider``/``--model``: the provider name is the key the models.json
        # entry is registered under (default ``local`` for a vLLM endpoint).
        provider = options.get("provider")
        if provider:
            argv += ["--provider", str(provider), "--model", model.model]
        else:
            argv += ["--model", model.model]
        if options.get("tools"):
            argv += ["--tools", str(options["tools"])]
        if options.get("approve"):
            # Trust project-local .pi config for this process; needed when the
            # task image carries its own settings and nobody can answer a prompt.
            argv += ["--approve"]
        if options.get("no_session", True):
            # A benchmark instance must not inherit (or write) a user session:
            # resuming one would leak context between tasks.
            argv += ["--no-session"]
        instruction = str(prompt)
        # pi has no documented system-prompt flag, so the shared preamble is
        # carried at the head of the instruction -- the same
        # benchmarks/agents/agent.md that mini-code reads and Claude Code gets
        # appended to its system prompt.
        _, preamble = load_agent_preamble()
        if preamble.strip():
            instruction = f"{preamble.rstrip()}\n\n{instruction}"
        argv += (["--", instruction] if instruction.lstrip().startswith("-")
                 else [instruction])
        return argv

    def env(self, model):
        env = {}
        if model.api_key_env:
            env[model.api_key_env] = "{env:%s}" % model.api_key_env
        # Pi's models.json interpolates ``$NAME``/``${NAME}``, so pointing it at
        # the run's endpoint needs no file rewrite -- see configs/pi_models.json.
        # It is the server *root*: the config there appends ``/v1`` itself.
        env["PI_BENCH_BASE_URL"] = str(model.base_url).rstrip("/").removesuffix("/v1")
        env["PI_BENCH_MODEL"] = model.model
        return env

    def preflight(self, model, require_binary=True):
        problems = super().preflight(model)
        if require_binary and not which("pi"):
            problems.append(
                f"agent {self.label!r}: the 'pi' CLI is not on PATH "
                f"({self.install_hint})")
        return problems

    def install_commands(self):
        """Node + ``pi`` from npm (no apt: the .sif overlay breaks dpkg)."""
        return container_setup.node_commands() + container_setup.npm_global_commands(
            "@earendil-works/pi-coding-agent", "pi",
            version=PI_NPM_VERSION)

    def container_mounts(self):
        """No file to mount: the provider list is written per run (see below).

        Pi only interpolates ``$VAR`` inside ``apiKey``; a ``baseUrl`` written as
        ``$PI_BENCH_BASE_URL/v1`` is rejected with "Invalid URL". So the models
        file has to carry the endpoint literally, which means generating it.
        """
        return []

    def container_env(self, model):
        env = dict(self.env(model))
        env["PI_CODING_AGENT_DIR"] = f"{container_setup.PREFIX}/pi-config"
        return env

    def container_setup_files(self, model):
        """Concrete ``models.json`` for this run's endpoint (literal base URL)."""
        with open(os.path.join(_CONFIGS, "pi_models.json"), encoding="utf-8") as handle:
            document = json.load(handle)
        root = str(model.base_url).rstrip("/").removesuffix("/v1")
        provider = self.options().get("provider", "local")
        entry = document["providers"].setdefault(provider, {})
        entry["baseUrl"] = f"{root}/v1"
        entry["api"] = "openai-completions"
        entry["apiKey"] = "sk-no-key-required"
        entry.setdefault("models", [{"id": model.model, "name": model.model,
                                     "input": ["text"], "contextWindow": 200_000}])
        for spec in entry["models"]:
            spec["id"] = model.model
            # Match mini-code's benchmark budget: 200k context and a 32k reply.
            # Pi's model-registry default is 16k, which would make the baseline
            # look worse for a reason unrelated to the agent.
            spec["contextWindow"] = 200_000
            spec["maxTokens"] = 32_768
        return {f"{container_setup.PREFIX}/pi-config/models.json":
                json.dumps(document, indent=2) + "\n"}

    def harbor_selection(self, model):
        # Harbor ships a Pi agent, and it already knows how to point Pi at a
        # custom OpenAI-compatible endpoint -- so no bridge is needed here.
        #
        # The catch is that it only takes that path when the agent is given
        # ``model_api``: without it harbor invokes ``pi --provider openai`` with
        # no base URL, pi reaches api.openai.com with a dummy key, and every
        # session ends with empty content and ``usage {input: 0, output: 0}``.
        # The harness can only record that as a 0.0 reward, which reads exactly
        # like a model that tried and failed. vLLM serves the chat-completions
        # API, so that is the protocol to name.
        selection = {"agent": "pi", "kwargs": {"version": PI_NPM_VERSION}}
        if model.api == "openai":
            selection["kwargs"]["model_api"] = "openai-completions"
        return selection

    def metadata(self):
        payload = super().metadata()
        payload["models_file"] = "configs/pi_models.json"
        return payload
