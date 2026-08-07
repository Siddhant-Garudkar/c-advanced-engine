#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>
#include <assert.h>

/* --- Include Engine Implementation --- */
/* (Insert your core data structures and engine functions above this line) */

// Test harness macro
#define RUN_TEST(test_func) do { \
    printf("[RUNNING] %s...\n", #test_func); \
    test_func(); \
    printf("[PASS]    %s\n\n", #test_func); \
} while(0)

/* =========================================================================
 * TEST CASE 1: Lock-Free Stack (Basic LIFO & Boundary Conditions)
 * ========================================================================= */
void test_lock_free_stack_basic(void) {
    LockFreeStack stack;
    lf_stack_init(&stack);

    // Test 1.1: Empty stack pop
    assert(lf_stack_pop(&stack) == NULL);
    assert(atomic_load(&stack.count) == 0);

    // Test 1.2: LIFO ordering
    int a = 10, b = 20, c = 30;
    lf_stack_push(&stack, &a);
    lf_stack_push(&stack, &b);
    lf_stack_push(&stack, &c);

    assert(atomic_load(&stack.count) == 3);
    assert(*(int*)lf_stack_pop(&stack) == 30);
    assert(*(int*)lf_stack_pop(&stack) == 20);
    assert(*(int*)lf_stack_pop(&stack) == 10);
    assert(lf_stack_pop(&stack) == NULL);
    assert(atomic_load(&stack.count) == 0);
}

/* =========================================================================
 * TEST CASE 2: Lock-Free Stack (High Contention Concurrent Stress)
 * ========================================================================= */
#define NUM_STACK_THREADS 8
#define OPS_PER_THREAD 10000

typedef struct {
    LockFreeStack *stack;
    _Atomic(int) *pushed_sum;
    _Atomic(int) *popped_sum;
} StackThreadArgs;

void* stack_worker_push_pop(void *arg) {
    StackThreadArgs *args = (StackThreadArgs*)arg;
    for (int i = 1; i <= OPS_PER_THREAD; i++) {
        int *val = (int*)malloc(sizeof(int));
        *val = i;
        atomic_fetch_add(args->pushed_sum, i);
        lf_stack_push(args->stack, val);

        int *popped = (int*)lf_stack_pop(args->stack);
        if (popped) {
            atomic_fetch_add(args->popped_sum, *popped);
            free(popped);
        }
    }
    return NULL;
}

void test_lock_free_stack_concurrency(void) {
    LockFreeStack stack;
    lf_stack_init(&stack);

    pthread_t threads[NUM_STACK_THREADS];
    StackThreadArgs args[NUM_STACK_THREADS];
    _Atomic(int) total_pushed = 0;
    _Atomic(int) total_popped = 0;

    for (int i = 0; i < NUM_STACK_THREADS; i++) {
        args[i].stack = &stack;
        args[i].pushed_sum = &total_pushed;
        args[i].popped_sum = &total_popped;
        pthread_create(&threads[i], NULL, stack_worker_routine, &args[i]);
    }

    for (int i = 0; i < NUM_STACK_THREADS; i++) {
        pthread_join(threads[i], NULL);
    }

    // Drain remaining stack elements
    void *item;
    while ((item = lf_stack_pop(&stack)) != NULL) {
        atomic_fetch_add(&total_popped, *(int*)item);
        free(item);
    }

    // Verify mathematical integrity of atomic pushes vs pops
    assert(atomic_load(&total_pushed) == atomic_load(&total_popped));
    assert(atomic_load(&stack.count) == 0);
}

/* =========================================================================
 * TEST CASE 3: Slab Memory Allocator (Pool Saturation & Recycling)
 * ========================================================================= */
void test_slab_allocator_exhaustion_and_recycling(void) {
    SlabAllocator slab;
    slab_init(&slab);

    void *ptrs[SLAB_CAPACITY];

    // Test 3.1: Complete pool allocation
    for (size_t i = 0; i < SLAB_CAPACITY; i++) {
        ptrs[i] = slab_alloc(&slab);
        assert(ptrs[i] != NULL);
    }

    // Test 3.2: Pool exhaustion boundary test (1025th allocation fails)
    void *overflow_ptr = slab_alloc(&slab);
    assert(overflow_ptr == NULL);

    // Test 3.3: Recycle 1 chunk and re-allocate
    slab_free(&slab, ptrs[500]);
    void *recycled_ptr = slab_alloc(&slab);
    assert(recycled_ptr == ptrs[500]);

    // Test 3.4: Cleanup entire pool
    for (size_t i = 0; i < SLAB_CAPACITY; i++) {
        if (i != 500) slab_free(&slab, ptrs[i]);
    }
    slab_free(&slab, recycled_ptr);

    assert(atomic_load(&slab.free_list.count) == SLAB_CAPACITY);
}

/* =========================================================================
 * TEST CASE 4: Polymorphic VTable Execution
 * ========================================================================= */
void test_vtable_polymorphism(void) {
    SlabAllocator slab;
    slab_init(&slab);

    ComputeTask *task = create_compute_task(&slab, 999, 2.5);
    assert(task != NULL);
    assert(task->base.vtable != NULL);
    assert(task->base.id == 999);

    // Verify dynamic dispatch via vtable interface
    Object *obj = (Object*)task;
    obj->vtable->execute(obj);
    obj->vtable->destroy(obj);

    // Ensure memory chunk returned to slab pool after object destruction
    assert(atomic_load(&slab.free_list.count) == SLAB_CAPACITY);
}

/* =========================================================================
 * TEST CASE 5: Full Integration & Runtime Engine Stress Test
 * ========================================================================= */
void test_full_engine_integration(void) {
    LockFreeStack task_queue;
    lf_stack_init(&task_queue);

    SlabAllocator slab;
    slab_init(&slab);

    atomic_store(&running, true);

    #define STRESS_WORKERS 4
    pthread_t workers[STRESS_WORKERS];
    WorkerContext contexts[STRESS_WORKERS];

    for (int i = 0; i < STRESS_WORKERS; i++) {
        contexts[i].task_queue = &task_queue;
        contexts[i].worker_id = i + 1;
        pthread_create(&workers[i], NULL, worker_routine, &contexts[i]);
    }

    // Rapid concurrent task dispatch
    for (uint32_t i = 1; i <= 50; i++) {
        ComputeTask *task = create_compute_task(&slab, i, (double)i);
        if (task) {
            lf_stack_push(&task_queue, task);
        }
    }

    usleep(200000); // Allow threads to process batch

    atomic_store(&running, false);
    for (int i = 0; i < STRESS_WORKERS; i++) {
        pthread_join(workers[i], NULL);
    }

    assert(atomic_load(&task_queue.count) == 0);
}

/* =========================================================================
 * MAIN TEST RUNNER
 * ========================================================================= */
int main(void) {
    printf("====================================================\n");
    printf("     RUNNING C ENGINE VALIDATION TEST SUITE         \n");
    printf("====================================================\n\n");

    RUN_TEST(test_lock_free_stack_basic);
    RUN_TEST(test_lock_free_stack_concurrency);
    RUN_TEST(test_slab_allocator_exhaustion_and_recycling);
    RUN_TEST(test_vtable_polymorphism);
    RUN_TEST(test_full_engine_integration);

    printf("====================================================\n");
    printf("     ALL TEST CASES EXECUTED AND PASSED SUCCESSFULLY \n");
    printf("====================================================\n");

    return 0;
}
