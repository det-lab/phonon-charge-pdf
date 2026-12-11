# Convenience wrappers around the fpm build/test/install commands
# documented in the README ("Building from source").  Each target
# regenerates src/version.f90.inc first (not committed -- the build
# fails loudly without it rather than silently reporting a stale
# version).  The manual commands in the README remain the source of
# truth for the exact flags; this just saves retyping them.

# -cpp (gfortran)/-cpp (flang, already its default for .f90 but explicit
# here anyway): adr/0005's PpqFort_set_threads/get_threads guard their
# omp_lib usage with #ifdef _OPENMP, which needs preprocessing enabled to
# parse at all. ifx already gets this via -fpp.
GFORTRAN_FLAGS := -march=native -fopenmp -ftree-parallelize-loops=4 -fcoarray=single -fPIC -cpp
IFX_FLAGS      := -fpp -O3 -qopenmp -DHAVE_MULTI_IMAGE_SUPPORT=0
FLANG_FLAGS    := -O3 -fopenmp -fdo-concurrent-to-openmp=host -cpp

# adr/0007: libphonon_charge_pdf.so finds libassert.so/libjulienne.so next to
# itself, so LD_LIBRARY_PATH=lib is no longer required to import it. $ORIGIN
# must reach the linker literally: \$$ decodes to a literal \$ once make's own
# $$ -> $ substitution runs, and the shell's own "..." -> \$ -> $ escaping
# then strips the backslash, so neither make nor the shell ever expands it as
# a variable. Verify with `readelf -d lib/libphonon_charge_pdf.so` that the
# RUNPATH entry reads exactly "$ORIGIN".
RPATH_FLAGS := -Wl,-rpath,\$$ORIGIN -Wl,--enable-new-dtags

# ifx/flang read their link flags from the FPM_LDFLAGS environment variable
# (fpm's --link-flag has the same requirement, empirically -- it's not an
# env-var-vs-CLI difference), and fpm's own handling of that value for these
# two compilers passes it through one more layer of shell substitution than
# gfortran's --link-flag path does: a single \$ORIGIN (RPATH_FLAGS, above)
# survives that extra layer as a bare $ORIGIN, which ld then can't resolve
# (confirmed empirically -- RUNPATH ends up as garbage, not $ORIGIN or
# empty). One more level of escaping survives it correctly: \\\$$ decodes to
# a literal \$ after make's own $$ -> $ substitution and the shell's
# "..." -> \\\$ -> \$ escaping, leaving the one backslash that extra fpm
# layer itself then needs to strip.
RPATH_FLAGS_FPM_LDFLAGS := -Wl,-rpath,\\\$$ORIGIN -Wl,--enable-new-dtags

.PHONY: version test-gfortran test-ifx test-flang \
        install-gfortran install-ifx install-flang clean

version:
	python scripts/generate_version_include.py

test-gfortran: version
	fpm test --compiler gfortran --profile release --flag "$(GFORTRAN_FLAGS)"

test-ifx: version
	fpm test --compiler ifx --profile release --flag "$(IFX_FLAGS)"

test-flang: version
	fpm test --compiler flang --profile release --flag "$(FLANG_FLAGS)"

# Builds lib/libphonon_charge_pdf.so for the python ctypes interface.
# -fopenmp in --link-flag too (not just --flag): PpqFort_set_threads/
# get_threads (adr/0005) make real omp_lib calls even under gfortran
# (harmless but ineffective there -- its do concurrent loops aren't
# OpenMP-threaded regardless), which needs libgomp linked in or ctypes.CDLL
# fails with "undefined symbol: omp_get_max_threads_".
# rm -rf build in each target below: fpm's build cache is keyed on --flag,
# not --link-flag/FPM_LDFLAGS, so e.g. `make test-gfortran install-gfortran`
# would otherwise just copy fpm test's already-linked .so (no rpath flag at
# all there) instead of relinking it here -- confirmed via readelf showing
# no RUNPATH at all (not malformed) for this exact scenario, not assumed.
# The readelf check right after each install is a second, independent line
# of defense if that ever stops being true.
install-gfortran: version
	rm -rf build
	fpm install --prefix=. --compiler gfortran --profile release --flag "$(GFORTRAN_FLAGS)" --link-flag "-fopenmp $(RPATH_FLAGS)"
	readelf -d lib/libphonon_charge_pdf.so | grep -q 'RUNPATH.*\[\$$ORIGIN\]' || \
	  (echo "RUNPATH \$$ORIGIN missing from lib/libphonon_charge_pdf.so" >&2; exit 1)

install-ifx: version
	rm -rf build
	FPM_LDFLAGS="-liomp5 $(RPATH_FLAGS_FPM_LDFLAGS)" fpm install --prefix=. --compiler ifx --profile release --flag "$(IFX_FLAGS)"
	readelf -d lib/libphonon_charge_pdf.so | grep -q 'RUNPATH.*\[\$$ORIGIN\]' || \
	  (echo "RUNPATH \$$ORIGIN missing from lib/libphonon_charge_pdf.so" >&2; exit 1)

install-flang: version
	rm -rf build
	FPM_LDFLAGS="-fopenmp $(RPATH_FLAGS_FPM_LDFLAGS)" fpm install --prefix=. --compiler flang --profile release --flag "$(FLANG_FLAGS)"
	readelf -d lib/libphonon_charge_pdf.so | grep -q 'RUNPATH.*\[\$$ORIGIN\]' || \
	  (echo "RUNPATH \$$ORIGIN missing from lib/libphonon_charge_pdf.so" >&2; exit 1)

clean:
	rm -rf build lib src/version.f90.inc
