# JupyterLab config — LAN-exposed, no auth (behind router only!), jupyter-ai
# wired to local llama.cpp by env vars set in supervisord.conf.
c = get_config()  # noqa: F821

c.ServerApp.ip = "0.0.0.0"
c.ServerApp.port = 7681
c.ServerApp.open_browser = False
c.ServerApp.root_dir = "/workspace"

# LAN-only access — no token/password. If you expose beyond the LAN, set a token.
c.ServerApp.token = ""
c.ServerApp.password = ""
c.ServerApp.disable_check_xsrf = True
c.ServerApp.allow_origin = "*"
c.ServerApp.allow_remote_access = True

# Don't trust a cached token from first-boot
c.IdentityProvider.token = ""

# Terminals enabled so you can launch `claw` from a Jupyter terminal tab
c.ServerApp.terminals_enabled = True

# jupyter-ai defaults — user can still pick other models in the chat panel
c.AiExtension.default_language_model = "openai-chat:qwen3.6-35b-a3b"
c.AiExtension.default_embeddings_model = "openai:qwen3.6-35b-a3b"
