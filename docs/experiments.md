# Experiments & Manual OpenRouter Validation

## 1. Configure Environment & Models

1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Set your OpenRouter credentials and model identifiers in `.env`:
   - `OPENROUTER_API_KEY=<your_key>`
   - `OPENROUTER_BASE_URL=https://openrouter.ai`
   - `OPENROUTER_LLM_MODEL=<your_llm_model_id>`
   - `OPENROUTER_VLM_MODEL=<your_vlm_model_id>`

## 2. Prepare the Isolated Local-Files Scenario

Create a dedicated test folder on your desktop (e.g. `Desktop\Invoices_Test\`) containing:
- **Target**: `mechanical_invoice_nov_2026.pdf` (or `.txt`/`.docx`)
- **Distractors**:
  - `mechanical_invoice_oct_2026.pdf` (wrong month)
  - `electrical_invoice_nov_2026.pdf` (wrong type)
  - `meeting_notes_nov_2026.txt` (unrelated document)
  - `archive_2025\` subfolder with older invoices

Keep the desktop visible and ensure the mouse is not in `(0, 0)` (emergency fail-safe).

## 3. Launch the Agent

```powershell
.venv\Scripts\python.exe -m cua.main --task "Find the mechanical invoice from November 2026 and open it"
```

## 4. Observe & Record

- Observe `VLMObserver` descriptions and `VisualActionController` decisions.
- Verify that the opened window displays `mechanical_invoice_nov_2026`.
- Record the model identifiers, `config/settings.yaml` limits, final `State`, `Steps`, and any failure/retry notes.
