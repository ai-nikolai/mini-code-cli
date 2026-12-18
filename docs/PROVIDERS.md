# Model providers

mini-code supports named, reusable model providers so URL/model/API-key triples
do not have to be repeated on every command line.

Providers live in `providers.json` under mini-code's config directory
(`~/.config/mini-code/providers.json` by default; override with
`MINI_CODE_CONFIG_DIR` or `--providers-file`). The file is written atomically
with mode 0600.

```json
{
  "version": 1,
  "providers": [
    {
      "id": "deepseek",
      "name": "DeepSeek",
      "base_url": "https://api.deepseek.com",
      "model": "deepseek-chat",
      "api_key": "",
      "api_key_env": "DEEPSEEK_API_KEY"
    }
  ],
  "default_provider": "deepseek"
}
```

* `api_key` may be stored locally (mode 0600) or left empty and supplied via
  the named `api_key_env` environment variable.
* `base_url` must start with `http://` or `https://`; trailing slashes are
  stripped.
* API keys are never returned by `providers.list`/`state()`: only
  `has_api_key` and a masked `api_key_hint` are exposed.

## CLI

```bash
mini-code --provider deepseek --allowed-dir ./project
mini-code --list-providers
mini-code --provider deepseek --providers-file ./providers.json
```

`--provider` fills URL, model and API key from the named provider (or the
default provider) unless explicitly overridden by `--url`, `--model` or
`--api-key`.

## Protocol commands (`--protocol`)

| Command | Fields | Result |
| --- | --- | --- |
| `providers.list` | — | `result.providers` (public), `result.default_provider`, `result.file` |
| `providers.set` | `provider` object (or fields on the message) | upserts a provider; `set_default: true` selects it |
| `providers.delete` | `provider_id` | deletes a provider and updates the default |
| `providers.default` | `provider_id` (or null) | changes the default provider |
| `providers.use` | `provider_id` or `provider` | applies URL/model/API key to the active session and emits a fresh state |

## Python API

`mini_code_cli.providers` exposes `load_registry()`, `save_registry()`,
`state()`, `upsert_provider()`, `delete_provider()`,
`set_default_provider()` and `resolve_provider()`.
