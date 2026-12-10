# Security

What the scripts in this pack do:

- **Files.** They read your data and write only inside the `novibes/` workspace folder. Raw data files are never modified.
- **Network.** They use none. Any future upload, such as a Hugging Face push, will be opt-in with `--push` and will print the destination first.
- **Other programs.** They call tools such as `nvidia-smi` with argument lists, never through a shell.
- **Data as data.** Text inside your files is never executed or followed as instructions.
- **Workspace contents.** `hardware.json` stores a hash of the machine name, not the name itself.

Report a vulnerability through GitHub's private vulnerability reporting on this repository.
