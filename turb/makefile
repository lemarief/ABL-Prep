FC ?= gfortran

FFLAGS ?= -O3 -fPIC
LDFLAGS ?= -shared

SRC := sbcblk_ecmwf_nemo.F90
LIB := libecmwf_bulk.so

.PHONY: all clean check

all: $(LIB)

$(LIB): $(SRC)
	$(FC) $(FFLAGS) $(LDFLAGS) -o $@ $<

check: $(LIB)
	nm -D $(LIB) | grep turb_ecmwf_c

clean:
	rm -f $(LIB) *.o *.mod
