# Credentials and machine-local state

Do not commit Hugging Face tokens, private SSH/deploy keys, .env files, model
weights or virtualenvs. Log in using the provider CLI in a local terminal;
never paste a token into an agent conversation or supply it as a command argument.
Each computer needs its own authentication. The public repository can be cloned
without a GitHub token. A deploy key is optional for maintainers who need pushes;
keep its private half outside the checkout and limit its repository permissions.

Installers fetch external source and packages. Inspect the selected backend,
pins and upstream licenses before execution. Account approval/contact-sharing
forms are a human action. Discovery of a skill does not grant tool permissions
or override the host's sandbox/approval policy.

For a suspected leaked credential: revoke it through the provider, remove it
from local configuration/history as appropriate, and notify the repository owner
without posting the secret in a public issue. See THIRD_PARTY.md for upstreams.
