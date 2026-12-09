/* Times policy_forward on the target. Swap in another policy with:
   uv run policy2c export policy.pt -o esp32/main */
#include <stdint.h>
#include <stdio.h>

#include "esp_timer.h"
#include "policy.h"

#define RUNS 1000

void app_main(void) {
    float obs[POLICY_OBS_DIM], act[POLICY_ACT_DIM];
    int64_t t0, dt;
    int i;

    for (i = 0; i < POLICY_OBS_DIM; i++) obs[i] = 0.1f * (float)(i + 1);
    policy_forward(obs, act); /* warm the cache */

    t0 = esp_timer_get_time();
    for (i = 0; i < RUNS; i++) policy_forward(obs, act);
    dt = esp_timer_get_time() - t0;

    printf("policy_forward: %.2f us per call (%d calls)\n", (double)dt / RUNS, RUNS);
    for (i = 0; i < POLICY_ACT_DIM; i++) printf("act[%d] = %f\n", i, (double)act[i]);
}
