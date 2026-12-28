extern "C" int mark_sheet(void* q, const Vol* V, const Win* W, const double* E, uint8_t* K) { return each2(q, MarkSheet{*V, *W, E, K}, W->h, W->w); }
extern "C" int cut_sheet(void* q, const Vol* V, const Win* W, const double* E, uint8_t* o) { return each2(q, CutSheet{*V, *W, E, o}, W->h, W->w); }
extern "C" int mark_list(void* q, const Vol* V, const double* A, const double* B, long n, const double* E, int ne, uint8_t* K) { return each(q, MarkList{*V, A, B, E, ne, K}, n); }
extern "C" int cut_list(void* q, const Vol* V, const double* A, const double* B, long n, const double* E, int ne, uint8_t* o) { return each(q, CutList{*V, A, B, E, ne, n, o}, n); }
