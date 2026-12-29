"use client";

import * as React from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

interface AccordionContextValue {
  openValues: string[];
  toggleItem: (value: string) => void;
}

const AccordionContext = React.createContext<AccordionContextValue | undefined>(
  undefined
);

const AccordionItemContext = React.createContext<{ value: string } | undefined>(
  undefined
);

interface AccordionProps extends React.HTMLAttributes<HTMLDivElement> {
  type?: "multiple" | "single";
  value?: string[];
  defaultValue?: string[];
  onValueChange?: (value: string[]) => void;
}

function Accordion({
  type = "multiple",
  value,
  defaultValue = [],
  onValueChange,
  className,
  children,
  ...props
}: AccordionProps) {
  const [internalValue, setInternalValue] = React.useState<string[]>(defaultValue);
  const openValues = value !== undefined ? value : internalValue;

  const toggleItem = React.useCallback(
    (itemValue: string) => {
      const exists = openValues.includes(itemValue);
      const next =
        type === "single"
          ? exists
            ? []
            : [itemValue]
          : exists
          ? openValues.filter((v) => v !== itemValue)
          : [...openValues, itemValue];
      if (value === undefined) {
        setInternalValue(next);
      }
      onValueChange?.(next);
    },
    [openValues, type, value, onValueChange]
  );

  return (
    <AccordionContext.Provider value={{ openValues, toggleItem }}>
      <div className={cn("space-y-3", className)} {...props}>
        {children}
      </div>
    </AccordionContext.Provider>
  );
}

interface AccordionItemProps extends React.HTMLAttributes<HTMLDivElement> {
  value: string;
}

const AccordionItem = React.forwardRef<HTMLDivElement, AccordionItemProps>(
  ({ value, className, children, ...props }, ref) => (
    <AccordionItemContext.Provider value={{ value }}>
      <div
        ref={ref}
        data-accordion-value={value}
        className={cn(
          "overflow-hidden rounded-xl border border-border/80 bg-card/90 text-card-foreground shadow-sm backdrop-blur-sm dark:shadow-[inset_0_1px_0_0_rgba(255,255,255,0.06)]",
          className
        )}
        {...props}
      >
        {children}
      </div>
    </AccordionItemContext.Provider>
  )
);
AccordionItem.displayName = "AccordionItem";

const AccordionTrigger = React.forwardRef<
  HTMLButtonElement,
  React.ButtonHTMLAttributes<HTMLButtonElement>
>(({ className, children, ...props }, ref) => {
  const root = React.useContext(AccordionContext);
  const item = React.useContext(AccordionItemContext);
  if (!root || !item) {
    throw new Error("AccordionTrigger must be used inside AccordionItem");
  }
  const isOpen = root.openValues.includes(item.value);

  return (
    <h3 className="flex">
      <button
        ref={ref}
        type="button"
        aria-expanded={isOpen}
        data-state={isOpen ? "open" : "closed"}
        onClick={() => root.toggleItem(item.value)}
        className={cn(
          "flex flex-1 items-center justify-between gap-4 px-5 py-4 text-left text-base font-semibold transition-colors duration-150 hover:bg-muted/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
          className
        )}
        {...props}
      >
        <div className="min-w-0 flex-1">{children}</div>
        <ChevronDown
          className={cn(
            "h-4 w-4 shrink-0 text-muted-foreground transition-transform duration-200 ease-out",
            isOpen && "rotate-180 text-primary"
          )}
        />
      </button>
    </h3>
  );
});
AccordionTrigger.displayName = "AccordionTrigger";

const AccordionContent = React.forwardRef<
  HTMLDivElement,
  React.HTMLAttributes<HTMLDivElement>
>(({ className, children, ...props }, ref) => {
  const root = React.useContext(AccordionContext);
  const item = React.useContext(AccordionItemContext);
  if (!root || !item) {
    throw new Error("AccordionContent must be used inside AccordionItem");
  }
  const isOpen = root.openValues.includes(item.value);

  return (
    <AnimatePresence initial={false}>
      {isOpen && (
        <motion.div
          key="accordion-body"
          initial={{ height: 0, opacity: 0 }}
          animate={{ height: "auto", opacity: 1 }}
          exit={{ height: 0, opacity: 0 }}
          transition={{ duration: 0.26, ease: [0.23, 1, 0.32, 1] }}
          className="overflow-hidden text-sm"
        >
          <div ref={ref} className={cn("border-t px-5 pb-6 pt-5", className)} {...props}>
            {children}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
});
AccordionContent.displayName = "AccordionContent";

export { Accordion, AccordionItem, AccordionTrigger, AccordionContent };
