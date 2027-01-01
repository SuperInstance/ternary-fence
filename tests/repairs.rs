use std::sync::mpsc;
use std::time::Duration;
use ternary_fence::*;

/// True if waiting on the fence returns within two seconds.
fn returns(f: Fence) -> bool {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        f.wait();
        tx.send(()).ok();
    });
    rx.recv_timeout(Duration::from_secs(2)).is_ok()
}

#[test]
fn a_held_fence_is_not_recycled() {
    let m = FenceManager::new();
    let held = m.create_fence();
    m.signal_fence(held.id());
    assert_eq!(m.cleanup_completed(), 1);
    let fresh = m.create_fence();
    assert_ne!(fresh.id(), held.id());
    assert!(returns(held));
}

#[test]
fn an_endless_timeout_does_not_panic() {
    let f = Fence::new();
    f.signal();
    assert!(f.wait_timeout(Duration::MAX).is_ok());
}

#[test]
fn signalling_the_fence_itself_completes_it() {
    let m = FenceManager::new();
    let f = m.create_fence();
    f.signal();
    assert_eq!(m.get_status(f.id()), Some(FenceStatus::Completed));
    assert_eq!((m.active_count(), m.completed_count()), (0, 1));
    assert_eq!(m.cleanup_completed(), 1);
}
