FC ?= gfortran

COMMON_FFLAGS ?= -O3 -fPIC
COMMON_LDFLAGS ?= -shared

TKE_FFLAGS ?= -fopenmp
TKE_LDFLAGS ?= -fopenmp

BULK_SRC := sbcblk_ecmwf_nemo.F90
BULK_LIB := libecmwf_bulk.so

TKE_SRC := abltke_python_domain.F90
TKE_LIB := libabl_tke.so

.PHONY: all bulk tke check check-bulk check-tke clean

all: $(BULK_LIB) $(TKE_LIB)

bulk: $(BULK_LIB)

tke: $(TKE_LIB)

$(BULK_LIB): $(BULK_SRC)
	$(FC) $(COMMON_FFLAGS) $(COMMON_LDFLAGS) -o $@ $<

$(TKE_LIB): $(TKE_SRC)
	$(FC) $(COMMON_FFLAGS) $(TKE_FFLAGS) \
	      $(COMMON_LDFLAGS) $(TKE_LDFLAGS) -o $@ $<

check: check-bulk check-tke

check-bulk: $(BULK_LIB)
	nm -D $(BULK_LIB) | grep turb_ecmwf_c

check-tke: $(TKE_LIB)
	nm -D $(TKE_LIB) | grep -E 'abl_tke_(config|step_domain)_c'

clean:
	rm -f $(BULK_LIB) $(TKE_LIB) *.o *.mod
