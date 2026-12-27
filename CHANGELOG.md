# Changelog

## 0.1.1

- A pooled fence that clones still hold is no longer reset under them, so their waits return.
- `wait_timeout(Duration::MAX)` waits instead of panicking.
- A managed fence signalled directly now shows as `Completed`.
- Licence is MIT.
