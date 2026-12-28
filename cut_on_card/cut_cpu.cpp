// cut.h on the processor, for machines without a card and for checks. g++ -O3 -mavx2 -mfma -ffp-contract=off -fopenmp
#include "cut.h"
template <class F> int each(void*, F f, long n) {
#pragma omp parallel for schedule(dynamic, 4096)
    for (long i = 0; i < n; i++) f(i);
    return 0;
}
template <class F> int each2(void* q, F f, int h, int w) { return each(q, f, (long)h * w); }
#include "cut_api.h"
