package engine

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestBoundedGate(t *testing.T) {
	t.Parallel()

	gate := newBoundedGate(1)
	releaseFirst, err := gate.acquire(context.Background())
	if err != nil {
		t.Fatalf("first acquire: %v", err)
	}

	// Start 1 waiter that blocks on the semaphore while holder is active.
	waiterDone := make(chan error, 1)
	waiterEntered := make(chan struct{})
	go func() {
		close(waiterEntered)
		rel, wErr := gate.acquire(context.Background())
		if wErr == nil {
			rel()
		}
		waiterDone <- wErr
	}()
	<-waiterEntered

	// Poll briefly until waiter is queued (waiting count == 1).
	deadline := time.Now().Add(time.Second)
	for gate.waiting.Load() < 1 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}

	// Next caller exceeds maxQueueDepth=1 and fails fast with ErrBusy.
	if _, busyErr := gate.acquire(context.Background()); !errors.Is(busyErr, ErrBusy) {
		t.Fatalf("expected ErrBusy when queue full, got %v", busyErr)
	}

	releaseFirst()
	if wErr := <-waiterDone; wErr != nil {
		t.Fatalf("queued waiter failed: %v", wErr)
	}
}
