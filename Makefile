# vek - Vector Engine Kernels
# Single build pipeline: library, tests, benchmarks

CC ?= gcc
CFLAGS_COMMON = -std=c11 -Wall -Wextra -pedantic -Iinclude -fPIC -fvisibility=hidden -DVEK_BUILDING \
    -fno-strict-aliasing -fwrapv
CFLAGS = $(CFLAGS_COMMON) -O3
SAN_FLAGS ?=
LDFLAGS = -lm

UNAME_S := $(shell uname -s 2>/dev/null)
UNAME_M := $(shell uname -m 2>/dev/null)

ifeq ($(UNAME_S),Darwin)
    LIB_SHARED = libvek.1.dylib
    LIB_SONAME = libvek.1.dylib
    LIB_LINKNAME = libvek.dylib
    SHLIB_FLAGS = -dynamiclib -Wl,-install_name,@rpath/libvek.1.dylib
    LDFLAGS += -lpthread
else ifeq ($(OS),Windows_NT)
    LIB_SHARED = libvek.dll
    LIB_SONAME =
    LIB_LINKNAME =
    SHLIB_FLAGS = -shared
    EXE_EXT = .exe
else
    LIB_SHARED = libvek.so.1.2.0
    LIB_SONAME = libvek.so.1
    LIB_LINKNAME = libvek.so
    SHLIB_FLAGS = -shared -Wl,-soname,libvek.so.1 -Wl,--version-script,src/libvek.map
    LDFLAGS += -lpthread
endif

ifneq (,$(filter $(UNAME_M),x86_64 AMD64))
    FLAGS_SSE2 = -msse2
    FLAGS_AVX2 = -msse2 -mavx -mavx2 -mfma
    ifneq (,$(filter $(UNAME_S),Linux))
        FLAGS_AVX512 = -msse2 -mavx -mavx2 -mfma -mavx512f -mavx512vl -mavx512bw -mavx512dq -mavx512vnni -mavx512vpopcntdq
        CFLAGS += -DVEK_HAVE_AVX512=1
    endif
endif

ifneq (,$(filter $(UNAME_M),aarch64 arm64))
    FLAGS_NEON = -march=armv8-a+simd
endif

SRC = src/scalar/kernels.c src/dispatch.c
ifneq (,$(filter $(UNAME_M),x86_64 AMD64))
    SRC += src/x86/sse2.c src/x86/avx2.c
    ifneq ($(FLAGS_AVX512),)
        SRC += src/x86/avx512.c
    endif
endif
ifneq (,$(filter $(UNAME_M),aarch64 arm64))
    SRC += src/arm/neon.c
endif

OBJ = $(SRC:.c=.o)

LIB_STATIC = libvek.a
TEST = test_kernels$(EXE_EXT)
TEST_BACKENDS = test_backends$(EXE_EXT)
TEST_DIFF = test_diff$(EXE_EXT)
BENCH = bench_kernels$(EXE_EXT)
EXAMPLE = example_basic$(EXE_EXT)

.PHONY: all lib test bench clean install abi-check abi-signatures ubsan asan msan fuzz warn clang debug soak

all: lib test

lib: $(LIB_STATIC) $(LIB_SHARED)

$(LIB_STATIC): $(OBJ)
	ar rcs $@ $^

$(LIB_SHARED): $(OBJ)
	$(CC) $(SHLIB_FLAGS) $(SAN_FLAGS) -o $@ $^ $(LDFLAGS)
ifneq ($(LIB_LINKNAME),)
ifneq ($(LIB_SONAME),$(LIB_SHARED))
	ln -sfn $(LIB_SHARED) $(LIB_SONAME)
	ln -sfn $(LIB_SONAME) $(LIB_LINKNAME)
else
	ln -sfn $(LIB_SHARED) $(LIB_LINKNAME)
endif
endif

src/scalar/kernels.o: src/scalar/kernels.c include/vek.h src/internal.h
	$(CC) $(CFLAGS) $(SAN_FLAGS) -fno-tree-vectorize -ffp-contract=off -c $< -o $@

src/dispatch.o: src/dispatch.c include/vek.h
	$(CC) $(CFLAGS) $(SAN_FLAGS) -c $< -o $@

src/x86/sse2.o: src/x86/sse2.c include/vek.h
	$(CC) $(CFLAGS) $(SAN_FLAGS) $(FLAGS_SSE2) -c $< -o $@

src/x86/avx2.o: src/x86/avx2.c include/vek.h
	$(CC) $(CFLAGS) $(SAN_FLAGS) $(FLAGS_AVX2) -c $< -o $@

src/x86/avx512.o: src/x86/avx512.c include/vek.h
	$(CC) $(CFLAGS) $(SAN_FLAGS) $(FLAGS_AVX512) -c $< -o $@

src/arm/neon.o: src/arm/neon.c include/vek.h
	$(CC) $(CFLAGS) $(SAN_FLAGS) $(FLAGS_NEON) -c $< -o $@

test: $(TEST) $(TEST_BACKENDS) $(TEST_DIFF) $(EXAMPLE) $(LIB_SHARED)
	./$(TEST)
	./$(TEST_BACKENDS)
	./$(TEST_DIFF)
	./$(EXAMPLE)

$(TEST): tests/test_kernels.c $(LIB_STATIC)
	$(CC) $(CFLAGS) $(SAN_FLAGS) -o $@ $< $(LIB_STATIC) $(LDFLAGS)

$(TEST_BACKENDS): tests/test_backends.c $(LIB_STATIC)
	$(CC) $(CFLAGS) $(SAN_FLAGS) -o $@ $< $(LIB_STATIC) $(LDFLAGS)

$(TEST_DIFF): tests/test_diff.c $(LIB_STATIC)
	$(CC) $(CFLAGS) $(SAN_FLAGS) -fno-tree-vectorize -ffp-contract=off -o $@ $< $(LIB_STATIC) $(LDFLAGS)

$(EXAMPLE): examples/c/basic.c $(LIB_STATIC)
	$(CC) $(CFLAGS) $(SAN_FLAGS) -o $@ $< $(LIB_STATIC) $(LDFLAGS)

bench: $(BENCH) $(LIB_SHARED)
	./$(BENCH) 10000

$(BENCH): bench/bench_kernels.c $(LIB_STATIC)
	$(CC) $(CFLAGS) $(SAN_FLAGS) -o $@ $< $(LIB_STATIC) $(LDFLAGS)

abi-check: $(LIB_SHARED)
	sh scripts/check-abi.sh $(if $(LIB_LINKNAME),$(LIB_LINKNAME),$(LIB_SHARED))

# Full public-API compatibility: builds the BASE tag in a worktree and
# compares DWARF signatures with abi-compliance-checker (needs the tag).
# The script rebuilds objects for another CC and arch; stale ones must go.
abi-signatures:
	$(MAKE) clean
	sh scripts/check-abi-signatures.sh

PREFIX ?= /usr/local
install: $(LIB_STATIC) $(LIB_SHARED)
	install -d $(DESTDIR)$(PREFIX)/include
	install -d $(DESTDIR)$(PREFIX)/lib
	install -d $(DESTDIR)$(PREFIX)/lib/pkgconfig
	install -m 644 include/vek.h src/internal.h $(DESTDIR)$(PREFIX)/include/
	install -m 644 $(LIB_STATIC) $(DESTDIR)$(PREFIX)/lib/
	install -m 755 $(LIB_SHARED) $(DESTDIR)$(PREFIX)/lib/
ifneq ($(LIB_LINKNAME),)
ifneq ($(LIB_SONAME),$(LIB_SHARED))
	ln -sfn $(LIB_SHARED) $(DESTDIR)$(PREFIX)/lib/$(LIB_SONAME)
	ln -sfn $(LIB_SONAME) $(DESTDIR)$(PREFIX)/lib/$(LIB_LINKNAME)
else
	ln -sfn $(LIB_SHARED) $(DESTDIR)$(PREFIX)/lib/$(LIB_LINKNAME)
endif
endif
	sed 's|@PREFIX@|$(PREFIX)|g' pkgconfig/vek.pc.in > $(DESTDIR)$(PREFIX)/lib/pkgconfig/vek.pc

clean:
	rm -f $(OBJ) $(LIB_STATIC) $(LIB_SHARED) $(LIB_SONAME) $(LIB_LINKNAME) \
	    $(TEST) $(TEST_BACKENDS) $(TEST_DIFF) $(BENCH) $(EXAMPLE) \
	    libvek.so libvek.so.1 libvek.so.1.2.0 libvek.dylib libvek.1.dylib \
	    fuzz_kernels
	rm -rf fuzz/build

debug: clean
	$(MAKE) all CFLAGS="$(CFLAGS_COMMON) -g -O0" SAN_FLAGS="-fsanitize=address -fno-omit-frame-pointer" LDFLAGS="$(LDFLAGS) -fsanitize=address"

warn: clean
	$(MAKE) all CFLAGS="$(CFLAGS_COMMON) -O3 -Werror"

clang: clean
	$(MAKE) all CC=clang

# Each target builds and runs the suites under its sanitizer.
ubsan:
	$(MAKE) --no-print-directory clean
	$(MAKE) --no-print-directory all SAN_FLAGS='-O1 -g -fsanitize=undefined -fno-sanitize-recover=undefined'

asan:
	$(MAKE) --no-print-directory clean
	$(MAKE) --no-print-directory all SAN_FLAGS='-O1 -g -fsanitize=address -fno-omit-frame-pointer'

msan:
	$(MAKE) --no-print-directory clean
	$(MAKE) --no-print-directory all CC=clang SAN_FLAGS='-O1 -g -fsanitize=memory -fno-omit-frame-pointer -fsanitize-memory-track-origins=2'

# The harness covers every kernel the build contains; the Makefile decides
# which ISA files are compiled, so arm64 runs its own libFuzzer build.
ifneq (,$(filter $(UNAME_M),x86_64 AMD64 aarch64 arm64))
FUZZ_CC      = clang
FUZZ_SAN     = -fsanitize=fuzzer -fno-sanitize-recover=all -fno-omit-frame-pointer
FUZZ_ADDR    = -fsanitize=address,undefined
FUZZ_AVX512  = $(if $(FLAGS_AVX512),-DVEK_HAVE_AVX512=1)
# SSE2 is not part of the arm64 toolchain, so the base ISA flag is x86-only
# while FLAGS_NEON carries the arm64 march.
ifeq ($(UNAME_M),x86_64)
FUZZ_ISA     = -msse2 $(FLAGS_AVX2) $(FLAGS_AVX512)
else
FUZZ_ISA     = $(FLAGS_NEON)
endif
FUZZ_OBJ     = $(patsubst %.c,fuzz/build/%.o,$(SRC))
FUZZ_CORPUS  = $(wildcard fuzz/corpus)

# Only the harness carries sanitizers, so a crash stack names vek frames.
# `make -j` needs every output directory to exist before any compile, so the
# directory is an order-only prerequisite of each object.
FUZZ_OBJDIRS = $(sort $(addprefix fuzz/build/,$(dir $(SRC))))
$(FUZZ_OBJDIRS):
	@mkdir -p $@

fuzz/build/%.o: %.c include/vek.h src/internal.h | $(FUZZ_OBJDIRS)
	$(FUZZ_CC) -std=c11 -O1 -g -Iinclude -DVEK_BUILDING $(FUZZ_AVX512) \
	    -fvisibility=hidden $(FUZZ_ISA) -fsanitize=address,undefined \
	    -c $< -o $@

fuzz_kernels: fuzz/fuzz_kernels.c $(FUZZ_OBJ) include/vek.h
	$(FUZZ_CC) -std=c11 -O1 -g -Iinclude $(FUZZ_SAN) $(FUZZ_ADDR) \
	    $(FUZZ_ISA) -fvisibility=hidden $< $(FUZZ_OBJ) -o $@ -lm -lpthread

fuzz: fuzz_kernels
	./fuzz_kernels $(if $(FUZZ_CORPUS),$(FUZZ_CORPUS)) -max_total_time=20 -timeout=10

# One input through the same harness body and instrumented objects, but
# linked without libFuzzer: the soak runner uses this to attribute a crash
# days later, and a crash here prints a plain sanitizer trace.
# The entrypoint is renamed so the harness body links without libFuzzer.
fuzz/build/repro: fuzz/fuzz_kernels.c fuzz/repro_main.c $(FUZZ_OBJ) include/vek.h
	$(FUZZ_CC) -std=c11 -O1 -g -Iinclude -DVEK_BUILDING $(FUZZ_AVX512) \
	    $(FUZZ_ISA) -fvisibility=hidden $(FUZZ_ADDR) \
	    -DLLVMFuzzerTestOneInput=vek_fuzz_target fuzz/fuzz_kernels.c \
	    fuzz/repro_main.c $(FUZZ_OBJ) -o $@ -lm -lpthread
else
fuzz:
	@echo "fuzz target needs x86_64 or arm64" && exit 1
endif

# Bounded 24-hour run: memory, CPU, pid, file-size and wall-clock caps, with
# the crash reproducer and log kept. SOAK_DIR overrides the artifact location.
soak:
	sh scripts/run-soak.sh $(SOAK_DIR)
