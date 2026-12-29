"use client";

import * as React from "react";
import { motion } from "framer-motion";
import { FileVideo, UploadCloud } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface UploadDropzoneProps {
  supportedExtensions: string[];
  onFileSelected: (file: File) => void;
  errorMessage?: string | null;
  compact?: boolean;
}

export function UploadDropzone({
  supportedExtensions,
  onFileSelected,
  errorMessage,
  compact = false,
}: UploadDropzoneProps) {
  const inputRef = React.useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = React.useState(false);

  const acceptAttr = supportedExtensions.map((ext) => `.${ext}`).join(",");

  const handleFiles = React.useCallback(
    (files: FileList | null) => {
      if (!files || files.length === 0) return;
      onFileSelected(files[0]);
    },
    [onFileSelected]
  );

  return (
    <div className="space-y-2">
      <motion.div
        role="region"
        aria-label="Video file upload dropzone"
        initial={{ opacity: 0, y: 8, scale: 0.99 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        transition={{ duration: 0.25, ease: [0.23, 1, 0.32, 1] }}
        onDragEnter={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setDragging(true);
        }}
        onDragOver={(e) => {
          e.preventDefault();
          e.stopPropagation();
          if (!dragging) setDragging(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setDragging(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        className={cn(
          "relative flex flex-col items-center justify-center overflow-hidden rounded-xl border-2 border-dashed text-center transition-colors duration-150 dark:shadow-[inset_0_1px_0_0_rgba(255,255,255,0.05)]",
          compact ? "px-5 py-6" : "px-6 py-14",
          dragging
            ? "border-primary bg-primary/10"
            : "border-border/90 bg-card/75 hover:border-primary/50 hover:bg-card"
        )}
      >
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -top-24 left-1/2 h-48 w-96 -translate-x-1/2 rounded-full bg-cyan-500/[0.06] blur-2xl"
        />

        <input
          ref={inputRef}
          type="file"
          accept={acceptAttr}
          className="sr-only"
          aria-label="Select video file"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />

        <motion.div
          animate={dragging ? { scale: 1.06 } : { scale: 1 }}
          transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
          className="mb-3.5 flex h-12 w-12 items-center justify-center rounded-xl border border-primary/25 bg-primary/10 text-primary shadow-sm"
        >
          {dragging ? (
            <FileVideo className="h-6 w-6" />
          ) : (
            <UploadCloud className="h-6 w-6" />
          )}
        </motion.div>

        <p className="text-base font-semibold tracking-tight">
          Upload a video file
        </p>
        <p className="mt-1 max-w-md text-xs text-muted-foreground sm:text-sm">
          Drag and drop an environmental audio-visual clip here, or browse from disk.
        </p>

        <div className="mt-3 flex flex-wrap items-center justify-center gap-1.5">
          {supportedExtensions.map((ext) => (
            <span
              key={ext}
              className="rounded border border-border/80 bg-background/70 px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-muted-foreground"
            >
              {ext}
            </span>
          ))}
        </div>

        <Button
          type="button"
          variant="outline"
          size="sm"
          className="mt-5"
          onClick={() => inputRef.current?.click()}
        >
          Browse files
        </Button>
      </motion.div>

      {errorMessage && (
        <p className="text-xs font-medium text-red-500" role="alert">
          {errorMessage}
        </p>
      )}
    </div>
  );
}
