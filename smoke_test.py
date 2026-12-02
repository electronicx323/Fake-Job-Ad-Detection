import numpy as np
from inference import JobGuard

model = JobGuard()
examples = [
    ("Software Developer", "We are hiring a software developer to maintain web applications, review code, and collaborate with our engineering team. Applicants should have experience with Python, SQL, and version control."),
    ("Remote Data Entry Assistant", "Work from home and earn $5,000 per month with no experience. Immediate start. Send a registration fee before beginning work. Contact the recruiter directly for payment instructions.")
]
for title, description in examples:
    result = model.predict(title, description)
    for key in ("baseline", "mlp"):
        assert np.isfinite(result[f"{key}_score"])
        assert 0 <= result[f"{key}_score"] <= 1
        assert result[f"{key}_flag"] == (result[f"{key}_score"] >= model.config[f"{key}_threshold"])
    print(title, result)
try:
    model.predict("", "")
except ValueError:
    pass
else:
    raise AssertionError("Empty input should be rejected")
print("Smoke tests passed.")
