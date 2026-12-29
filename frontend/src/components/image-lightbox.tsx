"use client";

import * as React from "react";
import { motion } from "framer-motion";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

export interface LightboxImage {
  src: string;
  title: string;
  subtitle?: string;
}

interface ImageLightboxProps {
  image: LightboxImage | null;
  onOpenChange: (open: boolean) => void;
}

export function ImageLightbox({ image, onOpenChange }: ImageLightboxProps) {
  return (
    <Dialog open={Boolean(image)} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-5xl border-border/80 bg-card/95 backdrop-blur-xl">
        {image && (
          <motion.div
            initial={{ opacity: 0, scale: 0.97 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.2, ease: [0.23, 1, 0.32, 1] }}
            className="space-y-3"
          >
            <DialogHeader>
              <DialogTitle>{image.title}</DialogTitle>
              {image.subtitle && (
                <p className="font-mono text-xs text-muted-foreground">
                  {image.subtitle}
                </p>
              )}
            </DialogHeader>
            <div className="flex max-h-[75dvh] items-center justify-center overflow-auto rounded-lg border border-border/70 bg-black/40 p-2.5">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={image.src}
                alt={image.title}
                className="max-h-[70dvh] w-auto max-w-full rounded object-contain shadow-lg"
              />
            </div>
          </motion.div>
        )}
      </DialogContent>
    </Dialog>
  );
}
