MODULE_big = pg_learned_btree
OBJS = pg_learned_btree.o lbt_policy.o lbt_insert.o lbt_dedup.o lbt_splitloc.o

EXTENSION = pg_learned_btree
DATA = pg_learned_btree--1.0.sql
PGFILEDESC = "pg_learned_btree - zero-kernel-patch adaptive 2D learned nbtree policy with online bgworker training"

PG_CPPFLAGS = -Iinclude
PG_CFLAGS = -Wno-declaration-after-statement -fvisibility=hidden

REGRESS = pg_learned_btree_regress

PG_CONFIG ?= pg_config

ifneq ($(MAKECMDGOALS),test-trainer)
PGXS := $(shell $(PG_CONFIG) --pgxs)
include $(PGXS)
endif

.PHONY: test-trainer
test-trainer:
	$(CC) -std=gnu99 -O2 -Wall -Wextra -Werror -pthread -I. -Iinclude \
		-o test_lbt_online_trainer tests/test_lbt_online_trainer.c
	./test_lbt_online_trainer
	rm -f test_lbt_online_trainer
